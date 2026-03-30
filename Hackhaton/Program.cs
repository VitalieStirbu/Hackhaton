// DatabaseChatApi.cs
// Single-file .NET 8 Minimal API — AI chat over PostgreSQL using Ollama (free, local)
//
// Required NuGet packages:
//   dotnet add package Microsoft.SemanticKernel --version 1.21.0
//   dotnet add package Microsoft.SemanticKernel.Connectors.Ollama --version 1.21.0-alpha
//   dotnet add package Npgsql --version 8.0.3
//
// Prerequisites:
//   1. Install Ollama: https://ollama.com
//   2. Pull a model: ollama pull llama3.2   (or mistral, phi4-mini)
//   3. Ollama runs automatically at http://localhost:11434
//
// Configuration (appsettings.json or environment variables):
//   ConnectionStrings__Postgres = "Host=localhost;Port=5432;Database=yourdb;Username=youruser;Password=yourpass"
//   Ollama__ModelId             = "llama3.2"          (default)
//   Ollama__Endpoint            = "http://localhost:11434"  (default)

using System.ComponentModel;
using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Mvc;
using Microsoft.SemanticKernel;
using Microsoft.SemanticKernel.ChatCompletion;
using Npgsql;

// ---------------------------------------------------------------------------
// App bootstrap
// ---------------------------------------------------------------------------
var builder = WebApplication.CreateBuilder(args);

var connectionString = builder.Configuration.GetConnectionString("Postgres")
    ?? throw new InvalidOperationException("Missing ConnectionStrings__Postgres");

var ollamaModel = builder.Configuration["Ollama:ModelId"] ?? "mistral";
var ollamaEndpoint = builder.Configuration["Ollama:Endpoint"] ?? "http://localhost:11434";

// Register Semantic Kernel with the Ollama connector and our DB plugin
#pragma warning disable SKEXP0070 // Type is for evaluation purposes only and is subject to change or removal in future updates. Suppress this diagnostic to proceed.
builder.Services
    .AddKernel()
    .AddOllamaChatCompletion(ollamaModel, new Uri(ollamaEndpoint))
    .Plugins.AddFromObject(new DatabasePlugin(connectionString), "database");
#pragma warning restore SKEXP0070 // Type is for evaluation purposes only and is subject to change or removal in future updates. Suppress this diagnostic to proceed.

builder.Services.AddScoped<DatabaseChatService>();
builder.Services.AddEndpointsApiExplorer();

var app = builder.Build();

// ---------------------------------------------------------------------------
// Endpoints
// ---------------------------------------------------------------------------

// Health check — verifies Ollama is reachable
app.MapGet("/api/chat/health", async (Kernel kernel) =>
{
    try
    {
        var chat = kernel.GetRequiredService<IChatCompletionService>();
        var history = new ChatHistory();
        history.AddUserMessage("Reply with only the word: OK");
        var result = await chat.GetChatMessageContentAsync(history);
        return Results.Ok(new { status = "healthy", model = ollamaModel, response = result.Content });
    }
    catch (Exception ex)
    {
        return Results.Problem($"Ollama not reachable: {ex.Message}");
    }
});

// Main chat endpoint
app.MapPost("/api/chat", async (
    [FromBody] AskRequest request,
    DatabaseChatService chatService) =>
{
    if (string.IsNullOrWhiteSpace(request.Question))
        return Results.BadRequest(new { error = "Question is required." });

    var response = await chatService.AskAsync(request.Question, request.History);
    return Results.Ok(response);
});

app.Run();

// ---------------------------------------------------------------------------
// Models
// ---------------------------------------------------------------------------

public record AskRequest(
    string Question,
    List<ChatMessage>? History = null   // optional — pass for multi-turn conversations
);

public record ChatMessage(
    string Role,     // "user" | "assistant"
    string Content
);

public record ChatResponse(
    string Answer,
    string? SqlGenerated,  // the SQL the model actually ran — useful for debugging
    bool Success
);

// ---------------------------------------------------------------------------
// DatabaseChatService  — orchestrates the agentic loop
// ---------------------------------------------------------------------------

public class DatabaseChatService
{
    private readonly Kernel _kernel;
    private readonly string _connectionString;
    private const int MaxIterations = 6;

    public DatabaseChatService(Kernel kernel, IConfiguration config)
    {
        _kernel = kernel;
        _connectionString = config.GetConnectionString("Postgres")!;
    }

    public async Task<ChatResponse> AskAsync(string userQuestion, List<ChatMessage>? history = null)
    {
        var chatService = _kernel.GetRequiredService<IChatCompletionService>();
        var dbPlugin = new DatabasePlugin(_connectionString);
        var chatHistory = new ChatHistory();

        // System prompt — defines the agent's behaviour and tool protocol
        chatHistory.AddSystemMessage(@"
You are a helpful data assistant. Users ask questions in plain English and you answer
them using real data from a PostgreSQL database.

You have exactly two tools. To use them, respond using this EXACT format:

--- To get the schema (ALWAYS do this first):
TOOL: get_schema

--- To run a SQL query:
TOOL: execute_query
SQL: SELECT your_query_here;

--- To give the final answer to the user:
ANSWER: your plain English answer here

Rules:
- ALWAYS call get_schema before writing any SQL. Never guess table/column names.
- Only write SELECT queries. Never INSERT, UPDATE, DELETE, DROP, or ALTER.
- Write clean PostgreSQL-compatible SQL.
- After receiving query results, always reply with ANSWER: followed by a concise,
  human-friendly summary of the data. Include numbers, counts, or totals when relevant.
- If the question cannot be answered from the data, say so clearly in the ANSWER.
- Never fabricate data.

Start every new question by calling get_schema.
");

        // Inject prior conversation turns for multi-turn support
        if (history is { Count: > 0 })
        {
            foreach (var msg in history)
            {
                if (msg.Role == "user") chatHistory.AddUserMessage(msg.Content);
                else if (msg.Role == "assistant") chatHistory.AddAssistantMessage(msg.Content);
            }
        }

        chatHistory.AddUserMessage(userQuestion);

        string? finalAnswer = null;
        string? sqlGenerated = null;

        // Agentic loop — the model calls tools until it produces ANSWER:
        for (int i = 0; i < MaxIterations; i++)
        {
            var result = await chatService.GetChatMessageContentAsync(chatHistory);
            var response = result.Content?.Trim() ?? "";

            // Always add the model's response to history so it has context
            chatHistory.AddAssistantMessage(response);

            // --- Tool: get_schema ---
            if (response.Contains("TOOL: get_schema", StringComparison.OrdinalIgnoreCase))
            {
                var schema = await dbPlugin.GetSchemaAsync();
                chatHistory.AddUserMessage($"[Schema result]\n{schema}");
                continue;
            }

            // --- Tool: execute_query ---
            if (response.Contains("TOOL: execute_query", StringComparison.OrdinalIgnoreCase))
            {
                var sql = ExtractSql(response);
                if (string.IsNullOrWhiteSpace(sql))
                {
                    chatHistory.AddUserMessage("[Error] Could not parse SQL from your response. Please retry with the exact format:\nTOOL: execute_query\nSQL: <your query>");
                    continue;
                }

                sqlGenerated = sql;
                var queryResult = await dbPlugin.ExecuteQueryAsync(sql);
                chatHistory.AddUserMessage($"[Query result]\n{queryResult}");
                continue;
            }

            // --- Final answer ---
            if (response.Contains("ANSWER:", StringComparison.OrdinalIgnoreCase))
            {
                finalAnswer = response
                    .Split("ANSWER:", StringSplitOptions.None).Last()
                    .Trim();
                break;
            }

            // Model responded with something unexpected — nudge it back on track
            chatHistory.AddUserMessage(
                "[System] Please continue. Either call a tool or provide ANSWER: with your response.");
        }

        return new ChatResponse(
            Answer: finalAnswer ?? "The assistant could not produce an answer. Try rephrasing your question.",
            SqlGenerated: sqlGenerated,
            Success: finalAnswer is not null
        );
    }

    // Parses "SQL: SELECT ..." from the model's raw response
    private static string? ExtractSql(string response)
    {
        var lines = response.Split('\n');

        var sqlLineIndex = Array.FindIndex(lines,
            l => l.TrimStart().StartsWith("SQL:", StringComparison.OrdinalIgnoreCase));

        if (sqlLineIndex < 0) return null;

        // SQL may span multiple lines — collect until a blank line or end
        var sb = new StringBuilder();
        for (int i = sqlLineIndex; i < lines.Length; i++)
        {
            var line = i == sqlLineIndex
                ? lines[i].Substring(lines[i].IndexOf("SQL:", StringComparison.OrdinalIgnoreCase) + 4).Trim()
                : lines[i].Trim();

            if (i > sqlLineIndex && string.IsNullOrWhiteSpace(line)) break;
            if (!string.IsNullOrWhiteSpace(line)) sb.AppendLine(line);
        }

        return sb.ToString().Trim();
    }
}

// ---------------------------------------------------------------------------
// DatabasePlugin  — the two tools the AI can call
// ---------------------------------------------------------------------------

public class DatabasePlugin
{
    private readonly string _connectionString;

    // Blocked keywords — belt-and-suspenders on top of the SELECT-only check
    private static readonly string[] DangerousKeywords =
        ["INSERT", "UPDATE", "DELETE", "DROP", "TRUNCATE", "ALTER", "CREATE", "EXEC", "EXECUTE", "GRANT", "REVOKE"];

    public DatabasePlugin(string connectionString)
    {
        _connectionString = connectionString;
    }

    [KernelFunction("get_schema")]
    [Description("Returns the full database schema: tables, columns, types, nullability, primary keys, and foreign key relationships. Always call this before writing any SQL.")]
    public async Task<string> GetSchemaAsync()
    {
        var sb = new StringBuilder();

        await using var conn = new NpgsqlConnection(_connectionString);
        await conn.OpenAsync();

        // 1. Get all user tables in public schema
        var tables = new List<string>();
        const string tablesQuery = """
            SELECT table_name
            FROM   information_schema.tables
            WHERE  table_schema = 'public'
              AND  table_type   = 'BASE TABLE'
            ORDER  BY table_name
            """;

        await using (var cmd = new NpgsqlCommand(tablesQuery, conn))
        await using (var rdr = await cmd.ExecuteReaderAsync())
            while (await rdr.ReadAsync())
                tables.Add(rdr.GetString(0));

        if (tables.Count == 0)
            return "No tables found in the public schema.";

        // 2. For each table, get columns + PK + FK metadata
        foreach (var table in tables)
        {
            sb.AppendLine($"TABLE: {table}");

            const string columnsQuery = """
                SELECT
                    c.column_name,
                    c.data_type,
                    c.is_nullable,
                    CASE WHEN pk.column_name IS NOT NULL THEN 'PK' ELSE '' END   AS key_type,
                    COALESCE(fk.foreign_table || '.' || fk.foreign_column, '')   AS fk_ref
                FROM information_schema.columns c

                LEFT JOIN (
                    SELECT ku.column_name
                    FROM   information_schema.table_constraints   tc
                    JOIN   information_schema.key_column_usage    ku
                           ON  tc.constraint_name = ku.constraint_name
                           AND tc.table_schema    = ku.table_schema
                    WHERE  tc.table_name      = @table
                      AND  tc.table_schema    = 'public'
                      AND  tc.constraint_type = 'PRIMARY KEY'
                ) pk ON c.column_name = pk.column_name

                LEFT JOIN (
                    SELECT
                        kcu.column_name,
                        ccu.table_name  AS foreign_table,
                        ccu.column_name AS foreign_column
                    FROM   information_schema.table_constraints         tc
                    JOIN   information_schema.key_column_usage          kcu
                           ON  tc.constraint_name = kcu.constraint_name
                           AND tc.table_schema    = kcu.table_schema
                    JOIN   information_schema.constraint_column_usage   ccu
                           ON  tc.constraint_name = ccu.constraint_name
                    WHERE  tc.table_name      = @table
                      AND  tc.table_schema    = 'public'
                      AND  tc.constraint_type = 'FOREIGN KEY'
                ) fk ON c.column_name = fk.column_name

                WHERE  c.table_name   = @table
                  AND  c.table_schema = 'public'
                ORDER  BY c.ordinal_position
                """;

            await using var cmd = new NpgsqlCommand(columnsQuery, conn);
            cmd.Parameters.AddWithValue("table", table);
            await using var rdr = await cmd.ExecuteReaderAsync();

            while (await rdr.ReadAsync())
            {
                var col = rdr.GetString(0);
                var type = rdr.GetString(1);
                var nullable = rdr.GetString(2) == "YES" ? "nullable" : "not null";
                var keyType = rdr.GetString(3);
                var fkRef = rdr.GetString(4);

                var line = $"  {col} ({type}, {nullable})";
                if (!string.IsNullOrEmpty(keyType)) line += $" [{keyType}]";
                if (!string.IsNullOrEmpty(fkRef)) line += $" -> {fkRef}";

                sb.AppendLine(line);
            }

            sb.AppendLine();
        }

        return sb.ToString();
    }

    [KernelFunction("execute_query")]
    [Description("Executes a PostgreSQL SELECT query and returns results as JSON. Only SELECT statements are permitted.")]
    public async Task<string> ExecuteQueryAsync(
        [Description("A valid PostgreSQL SELECT query. No writes or DDL allowed.")] string sqlQuery)
    {
        if (string.IsNullOrWhiteSpace(sqlQuery))
            return "Error: SQL query is empty.";

        var upper = sqlQuery.TrimStart().ToUpperInvariant();

        // Must start with SELECT or a CTE (WITH)
        if (!upper.StartsWith("SELECT") && !upper.StartsWith("WITH"))
            return "Error: Only SELECT (or WITH ... SELECT) queries are allowed.";

        // Block any dangerous keywords anywhere in the query
        foreach (var keyword in DangerousKeywords)
        {
            // Simple word-boundary check to avoid false positives (e.g. "CREATED_AT")
            if (System.Text.RegularExpressions.Regex.IsMatch(upper, $@"\b{keyword}\b"))
                return $"Error: Query contains forbidden keyword '{keyword}'.";
        }

        try
        {
            await using var conn = new NpgsqlConnection(_connectionString);
            await conn.OpenAsync();

            await using var cmd = new NpgsqlCommand(sqlQuery, conn)
            {
                CommandTimeout = 15 // seconds
            };

            await using var reader = await cmd.ExecuteReaderAsync();

            var columns = Enumerable.Range(0, reader.FieldCount)
                                    .Select(reader.GetName)
                                    .ToList();

            var rows = new List<Dictionary<string, object?>>();

            while (await reader.ReadAsync())
            {
                var row = new Dictionary<string, object?>();
                foreach (var col in columns)
                {
                    var ordinal = reader.GetOrdinal(col);
                    row[col] = reader.IsDBNull(ordinal) ? null : reader.GetValue(ordinal);
                }
                rows.Add(row);
            }

            if (rows.Count == 0)
                return "Query executed successfully but returned no rows.";

            // Cap at 200 rows to avoid flooding the context window
            var subset = rows.Take(200).ToList();
            var capped = rows.Count > 200 ? $"\n[Note: results capped at 200 rows out of {rows.Count} total]" : "";

            return JsonSerializer.Serialize(subset, new JsonSerializerOptions { WriteIndented = true }) + capped;
        }
        catch (PostgresException pgEx)
        {
            return $"PostgreSQL error ({pgEx.SqlState}): {pgEx.MessageText}";
        }
        catch (Exception ex)
        {
            return $"Query error: {ex.Message}";
        }
    }
}

/*
=============================================================================
EXAMPLE USAGE
=============================================================================

POST http://localhost:5000/api/chat
Content-Type: application/json

{
  "question": "How many orders were placed last month and what was the total revenue?"
}

--- Response ---
{
  "answer": "Last month there were 1,243 orders with a total revenue of $87,450.00. The average order value was $70.35.",
  "sqlGenerated": "SELECT COUNT(*) AS order_count, SUM(total_amount) AS revenue FROM orders WHERE created_at >= date_trunc('month', now() - interval '1 month') AND created_at < date_trunc('month', now())",
  "success": true
}

--- Multi-turn (follow-up question) ---
{
  "question": "Break that down by product category",
  "history": [
    { "role": "user",      "content": "How many orders were placed last month?" },
    { "role": "assistant", "content": "Last month there were 1,243 orders..." }
  ]
}

=============================================================================
HEALTH CHECK
=============================================================================

GET http://localhost:5000/api/chat/health
→ { "status": "healthy", "model": "llama3.2", "response": "OK" }

=============================================================================
MODEL GUIDE
=============================================================================

RAM     | Best model          | Notes
--------|---------------------|----------------------------------------------
8 GB    | llama3.2 (3B)       | Fast, good for simple queries
16 GB   | mistral (7B)        | Better SQL accuracy on complex joins
32 GB+  | llama3.1:8b / phi4  | Best reasoning, handles ambiguous questions

Switch model: set Ollama__ModelId in appsettings.json or env var, restart app.

=============================================================================
*/
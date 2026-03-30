// DatabaseChatApi.cs
// Single-file .NET 9 Minimal API — AI chat over PostgreSQL using Claude Sonnet 4.6
//
// Required NuGet packages:
//   dotnet add package Npgsql --version 8.0.3
//
// Configuration (appsettings.json or environment variables):
//   ConnectionStrings__Postgres = "Host=localhost;Port=5432;Database=yourdb;Username=youruser;Password=yourpass"
//   Anthropic__ApiKey           = "sk-ant-..."
//   Anthropic__Model            = "claude-sonnet-4-6"  (default)

using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using Microsoft.AspNetCore.Mvc;
using Npgsql;

// ---------------------------------------------------------------------------
// App bootstrap
// ---------------------------------------------------------------------------
var builder = WebApplication.CreateBuilder(args);

var connectionString = builder.Configuration.GetConnectionString("Postgres")
    ?? throw new InvalidOperationException("Missing ConnectionStrings__Postgres");

var anthropicApiKey = builder.Configuration["Anthropic:ApiKey"]
    ?? throw new InvalidOperationException("Missing Anthropic:ApiKey. Set it in appsettings.json or via environment variable Anthropic__ApiKey.");

var anthropicModel = builder.Configuration["Anthropic:Model"] ?? "claude-sonnet-4-6";

builder.Services.AddHttpClient("Anthropic", client =>
{
    client.BaseAddress = new Uri("https://api.anthropic.com/");
    client.DefaultRequestHeaders.Add("x-api-key", anthropicApiKey);
    client.DefaultRequestHeaders.Add("anthropic-version", "2023-06-01");
});

builder.Services.AddSingleton(new AnthropicSettings(anthropicModel));
builder.Services.AddScoped<DatabaseChatService>();
builder.Services.AddEndpointsApiExplorer();

var app = builder.Build();

// ---------------------------------------------------------------------------
// Endpoints
// ---------------------------------------------------------------------------

app.MapGet("/api/chat/health", async (IHttpClientFactory httpFactory, AnthropicSettings settings) =>
{
    try
    {
        var client = httpFactory.CreateClient("Anthropic");
        var body = new AnthropicRequest
        {
            Model = settings.Model,
            MaxTokens = 64,
            Messages = [new AnthropicMessage("user", "Reply with only the word: OK")]
        };

        var httpResponse = await client.PostAsJsonAsync("v1/messages", body, AnthropicJson.Options);
        httpResponse.EnsureSuccessStatusCode();

        var result = await httpResponse.Content.ReadFromJsonAsync<AnthropicResponse>(AnthropicJson.Options);
        var text = result?.Content?.FirstOrDefault()?.Text ?? "(empty)";
        return Results.Ok(new { status = "healthy", model = settings.Model, response = text });
    }
    catch (Exception ex)
    {
        return Results.Problem($"Claude API not reachable: {ex.Message}");
    }
});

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

public record AnthropicSettings(string Model);

public record AskRequest(
    string Question,
    List<ChatMessage>? History = null
);

public record ChatMessage(
    string Role,     // "user" | "assistant"
    string Content
);

public record ChatResponse(
    string Answer,
    string? SqlGenerated,
    bool Success
);

// ---------------------------------------------------------------------------
// Anthropic API DTOs
// ---------------------------------------------------------------------------

public class AnthropicRequest
{
    [JsonPropertyName("model")]
    public string Model { get; set; } = "";

    [JsonPropertyName("max_tokens")]
    public int MaxTokens { get; set; } = 4096;

    [JsonPropertyName("system")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? System { get; set; }

    [JsonPropertyName("messages")]
    public List<AnthropicMessage> Messages { get; set; } = [];
}

public class AnthropicMessage
{
    [JsonPropertyName("role")]
    public string Role { get; set; }

    [JsonPropertyName("content")]
    public string Content { get; set; }

    public AnthropicMessage(string role, string content)
    {
        Role = role;
        Content = content;
    }
}

public class AnthropicResponse
{
    [JsonPropertyName("content")]
    public List<AnthropicContentBlock>? Content { get; set; }

    [JsonPropertyName("stop_reason")]
    public string? StopReason { get; set; }
}

public class AnthropicContentBlock
{
    [JsonPropertyName("type")]
    public string Type { get; set; } = "";

    [JsonPropertyName("text")]
    public string? Text { get; set; }
}

public static class AnthropicJson
{
    public static readonly JsonSerializerOptions Options = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull
    };
}

// ---------------------------------------------------------------------------
// DatabaseChatService  — orchestrates the agentic loop
// ---------------------------------------------------------------------------

public class DatabaseChatService
{
    private readonly IHttpClientFactory _httpFactory;
    private readonly AnthropicSettings _settings;
    private readonly string _connectionString;
    private const int MaxIterations = 6;

    private const string SystemPrompt = @"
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
";

    public DatabaseChatService(IHttpClientFactory httpFactory, AnthropicSettings settings, IConfiguration config)
    {
        _httpFactory = httpFactory;
        _settings = settings;
        _connectionString = config.GetConnectionString("Postgres")!;
    }

    public async Task<ChatResponse> AskAsync(string userQuestion, List<ChatMessage>? history = null)
    {
        var dbPlugin = new DatabasePlugin(_connectionString);
        var messages = new List<AnthropicMessage>();

        if (history is { Count: > 0 })
        {
            foreach (var msg in history)
            {
                if (msg.Role is "user" or "assistant")
                    messages.Add(new AnthropicMessage(msg.Role, msg.Content));
            }
        }

        messages.Add(new AnthropicMessage("user", userQuestion));

        string? finalAnswer = null;
        string? sqlGenerated = null;

        for (int i = 0; i < MaxIterations; i++)
        {
            var responseText = await CallClaudeAsync(messages);

            messages.Add(new AnthropicMessage("assistant", responseText));

            if (responseText.Contains("TOOL: get_schema", StringComparison.OrdinalIgnoreCase))
            {
                var schema = await dbPlugin.GetSchemaAsync();
                messages.Add(new AnthropicMessage("user", $"[Schema result]\n{schema}"));
                continue;
            }

            if (responseText.Contains("TOOL: execute_query", StringComparison.OrdinalIgnoreCase))
            {
                var sql = ExtractSql(responseText);
                if (string.IsNullOrWhiteSpace(sql))
                {
                    messages.Add(new AnthropicMessage("user",
                        "[Error] Could not parse SQL from your response. Please retry with the exact format:\nTOOL: execute_query\nSQL: <your query>"));
                    continue;
                }

                sqlGenerated = sql;
                var queryResult = await dbPlugin.ExecuteQueryAsync(sql);
                messages.Add(new AnthropicMessage("user", $"[Query result]\n{queryResult}"));
                continue;
            }

            if (responseText.Contains("ANSWER:", StringComparison.OrdinalIgnoreCase))
            {
                finalAnswer = responseText
                    .Split("ANSWER:", StringSplitOptions.None).Last()
                    .Trim();
                break;
            }

            messages.Add(new AnthropicMessage("user",
                "[System] Please continue. Either call a tool or provide ANSWER: with your response."));
        }

        return new ChatResponse(
            Answer: finalAnswer ?? "The assistant could not produce an answer. Try rephrasing your question.",
            SqlGenerated: sqlGenerated,
            Success: finalAnswer is not null
        );
    }

    private async Task<string> CallClaudeAsync(List<AnthropicMessage> messages)
    {
        var client = _httpFactory.CreateClient("Anthropic");

        var request = new AnthropicRequest
        {
            Model = _settings.Model,
            MaxTokens = 4096,
            System = SystemPrompt,
            Messages = messages
        };

        var httpResponse = await client.PostAsJsonAsync("v1/messages", request, AnthropicJson.Options);

        if (!httpResponse.IsSuccessStatusCode)
        {
            var errorBody = await httpResponse.Content.ReadAsStringAsync();
            throw new InvalidOperationException(
                $"Anthropic API returned {httpResponse.StatusCode}: {errorBody}");
        }

        var result = await httpResponse.Content.ReadFromJsonAsync<AnthropicResponse>(AnthropicJson.Options);
        return result?.Content?.FirstOrDefault()?.Text?.Trim() ?? "";
    }

    private static string? ExtractSql(string response)
    {
        var lines = response.Split('\n');

        var sqlLineIndex = Array.FindIndex(lines,
            l => l.TrimStart().StartsWith("SQL:", StringComparison.OrdinalIgnoreCase));

        if (sqlLineIndex < 0) return null;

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

    private static readonly string[] DangerousKeywords =
        ["INSERT", "UPDATE", "DELETE", "DROP", "TRUNCATE", "ALTER", "CREATE", "EXEC", "EXECUTE", "GRANT", "REVOKE"];

    public DatabasePlugin(string connectionString)
    {
        _connectionString = connectionString;
    }

    public async Task<string> GetSchemaAsync()
    {
        var sb = new StringBuilder();

        await using var conn = new NpgsqlConnection(_connectionString);
        await conn.OpenAsync();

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

    public async Task<string> ExecuteQueryAsync(string sqlQuery)
    {
        if (string.IsNullOrWhiteSpace(sqlQuery))
            return "Error: SQL query is empty.";

        var upper = sqlQuery.TrimStart().ToUpperInvariant();

        if (!upper.StartsWith("SELECT") && !upper.StartsWith("WITH"))
            return "Error: Only SELECT (or WITH ... SELECT) queries are allowed.";

        foreach (var keyword in DangerousKeywords)
        {
            if (System.Text.RegularExpressions.Regex.IsMatch(upper, $@"\b{keyword}\b"))
                return $"Error: Query contains forbidden keyword '{keyword}'.";
        }

        try
        {
            await using var conn = new NpgsqlConnection(_connectionString);
            await conn.OpenAsync();

            await using var cmd = new NpgsqlCommand(sqlQuery, conn)
            {
                CommandTimeout = 15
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

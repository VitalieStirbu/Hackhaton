// DatabaseChatApi.cs
// Single-file .NET 9 Minimal API — AI chat over PostgreSQL using vLLM (Docker)
//
// Features:
//   - Native OpenAI function calling (tools API) for SQL execution
//   - Thinking / reasoning mode (Gemma 4 structured reasoning)
//   - Streaming endpoint with Server-Sent Events
//
// Required NuGet packages:
//   dotnet add package Npgsql --version 8.0.3
//
// Configuration (appsettings.json or environment variables):
//   ConnectionStrings__Postgres = "Host=localhost;Port=5432;Database=yourdb;Username=youruser;Password=yourpass"
//   Vllm__ModelId              = "google/gemma-4-31b-it"
//   Vllm__Endpoint             = "http://localhost:8000"

using System.Net.Http.Json;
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

var vllmModel = builder.Configuration["Vllm:ModelId"] ?? "google/gemma-4-31b-it";
var vllmEndpoint = builder.Configuration["Vllm:Endpoint"] ?? "http://localhost:8000";

builder.Services.AddSingleton(new VllmSettings(vllmModel, vllmEndpoint));

builder.Services.AddHttpClient("vllm", client =>
{
    client.BaseAddress = new Uri(vllmEndpoint);
    client.Timeout = TimeSpan.FromMinutes(5);
});

builder.Services.AddScoped<DatabaseChatService>();
builder.Services.AddEndpointsApiExplorer();

var app = builder.Build();

// ---------------------------------------------------------------------------
// Endpoints
// ---------------------------------------------------------------------------

app.MapGet("/api/chat/health", async (IHttpClientFactory httpFactory, VllmSettings settings) =>
{
    try
    {
        var client = httpFactory.CreateClient("vllm");
        var requestBody = new
        {
            model = settings.ModelId,
            messages = new[] { new { role = "user", content = "Reply with only the word: OK" } },
            temperature = 0.0,
            max_tokens = 10
        };
        var response = await client.PostAsJsonAsync("/v1/chat/completions", requestBody);
        response.EnsureSuccessStatusCode();
        var result = await response.Content.ReadFromJsonAsync<VllmChatResponse>();
        var text = result?.Choices?.FirstOrDefault()?.Message?.Content;
        return Results.Ok(new { status = "healthy", model = settings.ModelId, response = text });
    }
    catch (Exception ex)
    {
        return Results.Problem($"vLLM not reachable: {ex.Message}");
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

app.MapPost("/api/chat/stream", async (
    HttpContext httpContext,
    [FromBody] AskRequest request,
    DatabaseChatService chatService) =>
{
    if (string.IsNullOrWhiteSpace(request.Question))
    {
        httpContext.Response.StatusCode = 400;
        await httpContext.Response.WriteAsJsonAsync(new { error = "Question is required." });
        return;
    }

    httpContext.Response.ContentType = "text/event-stream";
    httpContext.Response.Headers.CacheControl = "no-cache";
    httpContext.Response.Headers.Connection = "keep-alive";

    await chatService.AskStreamingAsync(
        request.Question,
        request.History,
        httpContext.Response,
        httpContext.RequestAborted);
});

app.Run();

// ---------------------------------------------------------------------------
// Configuration & request/response models
// ---------------------------------------------------------------------------

public record VllmSettings(string ModelId, string Endpoint);

public record AskRequest(
    string Question,
    List<ChatMessage>? History = null
);

public record ChatMessage(
    string Role,
    string Content
);

public record ChatResponse(
    string Answer,
    string? SqlGenerated,
    string? Reasoning,
    bool Success
);

// ---------------------------------------------------------------------------
// OpenAI-compatible response models
// ---------------------------------------------------------------------------

public class VllmChatResponse
{
    [JsonPropertyName("choices")]
    public List<VllmChoice>? Choices { get; set; }
}

public class VllmChoice
{
    [JsonPropertyName("message")]
    public VllmMessage? Message { get; set; }

    [JsonPropertyName("finish_reason")]
    public string? FinishReason { get; set; }
}

public class VllmMessage
{
    [JsonPropertyName("role")]
    public string? Role { get; set; }

    [JsonPropertyName("content")]
    public string? Content { get; set; }

    [JsonPropertyName("reasoning_content")]
    public string? ReasoningContent { get; set; }

    [JsonPropertyName("tool_calls")]
    public List<VllmToolCall>? ToolCalls { get; set; }
}

public class VllmToolCall
{
    [JsonPropertyName("id")]
    public string? Id { get; set; }

    [JsonPropertyName("type")]
    public string? Type { get; set; }

    [JsonPropertyName("function")]
    public VllmFunctionCall? Function { get; set; }
}

public class VllmFunctionCall
{
    [JsonPropertyName("name")]
    public string? Name { get; set; }

    [JsonPropertyName("arguments")]
    public string? Arguments { get; set; }
}

// ---------------------------------------------------------------------------
// Tool definition (OpenAI tools format)
// ---------------------------------------------------------------------------

public static class ToolDefinitions
{
    public static readonly object ExecuteQueryTool = new
    {
        type = "function",
        function = new
        {
            name = "execute_query",
            description = "Execute a read-only SQL SELECT query against the PostgreSQL database and return the results as JSON.",
            parameters = new
            {
                type = "object",
                properties = new
                {
                    sql_query = new
                    {
                        type = "string",
                        description = "A PostgreSQL-compatible SELECT query. Only SELECT or WITH...SELECT queries are allowed."
                    }
                },
                required = new[] { "sql_query" }
            }
        }
    };

    public static readonly object[] All = [ExecuteQueryTool];
}

// ---------------------------------------------------------------------------
// DatabaseChatService — orchestrates the agentic loop
// ---------------------------------------------------------------------------

public class DatabaseChatService
{
    private readonly IHttpClientFactory _httpFactory;
    private readonly VllmSettings _settings;
    private readonly string _connectionString;
    private readonly ILogger<DatabaseChatService> _logger;
    private const int MaxIterations = 6;

    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull
    };

    private const string SystemPrompt = """
        You are a helpful data assistant. Users ask questions in plain English and you answer
        them using real data from a PostgreSQL database.

        Here is the database schema:

        TABLE: car
          id (integer, nullable)
          make (character varying, nullable)
          model (character varying, nullable)
          price (character varying, nullable)

        TABLE: categories
          id (integer, not null) [PK]
          name (character varying, not null)
          description (text, nullable)

        TABLE: customers
          id (integer, not null) [PK]
          first_name (character varying, not null)
          last_name (character varying, not null)
          email (character varying, not null)
          city (character varying, nullable)
          country (character varying, nullable)
          joined_at (timestamp without time zone, nullable)

        TABLE: departments
          id (integer, not null) [PK]
          name (character varying, not null)
          budget (numeric, not null)
          created_at (timestamp without time zone, nullable)

        TABLE: employees
          id (integer, not null) [PK]
          first_name (character varying, not null)
          last_name (character varying, not null)
          email (character varying, not null)
          department_id (integer, nullable) -> departments.id
          job_title (character varying, nullable)
          salary (numeric, nullable)
          hire_date (date, nullable)
          is_active (boolean, nullable)

        TABLE: order_items
          id (integer, not null) [PK]
          order_id (integer, nullable) -> orders.id
          product_id (integer, nullable) -> products.id
          quantity (integer, not null)
          unit_price (numeric, not null)

        TABLE: orders
          id (integer, not null) [PK]
          customer_id (integer, nullable) -> customers.id
          employee_id (integer, nullable) -> employees.id
          status (character varying, nullable)
          total_amount (numeric, nullable)
          created_at (timestamp without time zone, nullable)

        TABLE: person
          first_name (character varying, nullable)
          last_name (character varying, nullable)
          email (character varying, nullable)
          date_of_birth (date, nullable)
          country (character varying, nullable)
          gender (character varying, nullable)
          id (bigint, not null) [PK]

        TABLE: products
          id (integer, not null) [PK]
          name (character varying, not null)
          category_id (integer, nullable) -> categories.id
          price (numeric, not null)
          stock_qty (integer, nullable)
          is_active (boolean, nullable)
          created_at (timestamp without time zone, nullable)

        You have the execute_query tool to run SQL queries against this database.

        Rules:
        - Use the schema above to write correct SQL. Never guess table or column names.
        - Only write SELECT queries. Never INSERT, UPDATE, DELETE, DROP, or ALTER.
        - Write clean PostgreSQL-compatible SQL.
        - After receiving query results, provide a concise, human-friendly summary.
          Include numbers, counts, or totals when relevant.
        - If the question cannot be answered from the data, say so clearly.
        - Never fabricate data.
        """;

    public DatabaseChatService(
        IHttpClientFactory httpFactory,
        VllmSettings settings,
        IConfiguration config,
        ILogger<DatabaseChatService> logger)
    {
        _httpFactory = httpFactory;
        _settings = settings;
        _connectionString = config.GetConnectionString("Postgres")!;
        _logger = logger;
    }

    private List<object> BuildInitialMessages(string userQuestion, List<ChatMessage>? history)
    {
        var messages = new List<object> { new { role = "system", content = SystemPrompt } };

        if (history is { Count: > 0 })
        {
            foreach (var msg in history)
                messages.Add(new { role = msg.Role, content = msg.Content });
        }

        messages.Add(new { role = "user", content = userQuestion });
        return messages;
    }

    private object BuildRequestBody(object[] messages) => new
    {
        model = _settings.ModelId,
        messages,
        tools = ToolDefinitions.All,
        temperature = 0.0,
        max_tokens = 4096,
        chat_template_kwargs = new { enable_thinking = true }
    };

    // -----------------------------------------------------------------------
    // Non-streaming endpoint
    // -----------------------------------------------------------------------

    public async Task<ChatResponse> AskAsync(string userQuestion, List<ChatMessage>? history = null)
    {
        var dbPlugin = new DatabasePlugin(_connectionString);
        var messages = BuildInitialMessages(userQuestion, history);

        _logger.LogInformation("User question: {Question}", userQuestion);

        string? finalAnswer = null;
        string? sqlGenerated = null;
        string? reasoning = null;

        for (int i = 0; i < MaxIterations; i++)
        {
            _logger.LogInformation("Iteration {Iteration}/{Max}", i + 1, MaxIterations);

            var client = _httpFactory.CreateClient("vllm");
            var body = BuildRequestBody(messages.ToArray());

            var httpResp = await client.PostAsJsonAsync("/v1/chat/completions", body, JsonOpts);
            httpResp.EnsureSuccessStatusCode();

            var completion = await httpResp.Content.ReadFromJsonAsync<VllmChatResponse>();
            var message = completion?.Choices?.FirstOrDefault()?.Message;
            if (message is null) break;

            if (!string.IsNullOrEmpty(message.ReasoningContent))
            {
                reasoning = message.ReasoningContent;
                _logger.LogInformation("Reasoning:\n{Reasoning}", reasoning);
            }

            if (message.ToolCalls is { Count: > 0 })
            {
                AppendAssistantToolCallMessage(messages, message);
                sqlGenerated = await ExecuteToolCalls(messages, message.ToolCalls, dbPlugin);
                continue;
            }

            if (!string.IsNullOrEmpty(message.Content))
            {
                finalAnswer = message.Content.Trim();
                _logger.LogInformation("Final answer: {Answer}", finalAnswer);
                break;
            }

            _logger.LogWarning("No tool call or answer — nudging model");
            messages.Add(new { role = "user", content = "Please use the execute_query tool or provide your answer." });
        }

        if (finalAnswer is null)
            _logger.LogWarning("Exhausted {Max} iterations without an answer", MaxIterations);

        return new ChatResponse(
            Answer: finalAnswer ?? "The assistant could not produce an answer. Try rephrasing your question.",
            SqlGenerated: sqlGenerated,
            Reasoning: reasoning,
            Success: finalAnswer is not null
        );
    }

    // -----------------------------------------------------------------------
    // Streaming endpoint (Server-Sent Events)
    // -----------------------------------------------------------------------

    public async Task AskStreamingAsync(
        string userQuestion,
        List<ChatMessage>? history,
        HttpResponse httpResponse,
        CancellationToken ct)
    {
        var dbPlugin = new DatabasePlugin(_connectionString);
        var messages = BuildInitialMessages(userQuestion, history);

        _logger.LogInformation("User question (stream): {Question}", userQuestion);

        string? sqlGenerated = null;
        string? reasoning = null;

        for (int i = 0; i < MaxIterations && !ct.IsCancellationRequested; i++)
        {
            await WriteSseAsync(httpResponse, "status",
                new { step = "thinking", iteration = i + 1, max = MaxIterations }, ct);

            var client = _httpFactory.CreateClient("vllm");
            var body = BuildRequestBody(messages.ToArray());

            var httpResp = await client.PostAsJsonAsync("/v1/chat/completions", body, JsonOpts, ct);
            httpResp.EnsureSuccessStatusCode();

            var completion = await httpResp.Content.ReadFromJsonAsync<VllmChatResponse>(ct);
            var message = completion?.Choices?.FirstOrDefault()?.Message;
            if (message is null) break;

            if (!string.IsNullOrEmpty(message.ReasoningContent))
            {
                reasoning = message.ReasoningContent;
                await WriteSseAsync(httpResponse, "reasoning", new { content = reasoning }, ct);
            }

            if (message.ToolCalls is { Count: > 0 })
            {
                AppendAssistantToolCallMessage(messages, message);

                foreach (var tc in message.ToolCalls)
                {
                    if (tc.Function?.Name != "execute_query") continue;

                    var sql = ExtractSqlArg(tc);
                    sqlGenerated = sql;

                    await WriteSseAsync(httpResponse, "tool_call",
                        new { tool = "execute_query", sql }, ct);

                    var result = await dbPlugin.ExecuteQueryAsync(sql);

                    await WriteSseAsync(httpResponse, "tool_result",
                        new { result }, ct);

                    messages.Add(new { role = "tool", tool_call_id = tc.Id, content = result });
                }
                continue;
            }

            if (!string.IsNullOrEmpty(message.Content))
            {
                var answer = message.Content.Trim();
                await WriteSseAsync(httpResponse, "answer", new { content = answer }, ct);
                await WriteSseAsync(httpResponse, "done",
                    new { answer, sqlGenerated, reasoning, success = true }, ct);
                return;
            }

            messages.Add(new { role = "user", content = "Please use the execute_query tool or provide your answer." });
        }

        await WriteSseAsync(httpResponse, "done", new
        {
            answer = "The assistant could not produce an answer. Try rephrasing your question.",
            sqlGenerated,
            reasoning,
            success = false
        }, ct);
    }

    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------

    private void AppendAssistantToolCallMessage(List<object> messages, VllmMessage message)
    {
        messages.Add(new
        {
            role = "assistant",
            content = message.Content,
            tool_calls = message.ToolCalls!.Select(tc => new
            {
                id = tc.Id,
                type = tc.Type,
                function = new { name = tc.Function?.Name, arguments = tc.Function?.Arguments }
            }).ToArray()
        });
    }

    private async Task<string?> ExecuteToolCalls(
        List<object> messages, List<VllmToolCall> toolCalls, DatabasePlugin dbPlugin)
    {
        string? lastSql = null;

        foreach (var tc in toolCalls)
        {
            if (tc.Function?.Name != "execute_query") continue;

            var sql = ExtractSqlArg(tc);
            lastSql = sql;

            _logger.LogInformation("Tool call: execute_query — SQL: {Sql}", sql);
            var result = await dbPlugin.ExecuteQueryAsync(sql);
            _logger.LogInformation("Query result:\n{Result}", result);

            messages.Add(new { role = "tool", tool_call_id = tc.Id, content = result });
        }

        return lastSql;
    }

    private static string ExtractSqlArg(VllmToolCall tc)
    {
        try
        {
            var args = JsonSerializer.Deserialize<Dictionary<string, string>>(
                tc.Function?.Arguments ?? "{}");
            return args?.GetValueOrDefault("sql_query") ?? "";
        }
        catch
        {
            return tc.Function?.Arguments ?? "";
        }
    }

    private static async Task WriteSseAsync(
        HttpResponse response, string eventType, object data, CancellationToken ct)
    {
        var json = JsonSerializer.Serialize(data, JsonOpts);
        await response.WriteAsync($"event: {eventType}\ndata: {json}\n\n", ct);
        await response.Body.FlushAsync(ct);
    }
}

// ---------------------------------------------------------------------------
// DatabasePlugin — executes SQL queries against PostgreSQL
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

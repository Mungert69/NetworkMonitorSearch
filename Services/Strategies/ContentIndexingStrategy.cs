using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using NetworkMonitor.Objects;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace NetworkMonitor.Search.Services;

/// <summary>
/// One index for FAQ, docs, library, articles and blog content.
/// Records are item, chunk or FAQ entries produced by NetworkMonitorContent.
/// </summary>
public sealed class ContentIndexingStrategy : IndexingStrategyBase<ContentRecord>
{
    private const string TitleVectorFieldName = "title_embedding";
    private const string SummaryVectorFieldName = "summary_embedding";
    private const string BodyVectorFieldName = "body_embedding";
    private const string QuestionVectorFieldName = "question_embedding";

    public override string IndexName => "content";

    public override string GetVectorField(VectorSearchMode mode) =>
        mode switch
        {
            VectorSearchMode.question => QuestionVectorFieldName,
            VectorSearchMode.summary => SummaryVectorFieldName,
            _ => BodyVectorFieldName
        };

    public override IReadOnlyDictionary<string, float> GetDefaultFieldWeights() =>
        new Dictionary<string, float>
        {
            [TitleVectorFieldName] = 0.8f,
            [SummaryVectorFieldName] = 1f,
            [BodyVectorFieldName] = 1f,
            [QuestionVectorFieldName] = 1f
        };

    public override IEnumerable<string> GetFields(object item)
    {
        if (item is not ContentRecord record) return Array.Empty<string>();

        return new[]
        {
            record.Title,
            record.Summary,
            record.Body,
            record.Question,
            record.Answer
        }.Where(value => !string.IsNullOrWhiteSpace(value));
    }

    public override async Task EnsureEmbeddingsAsync(object item, IEmbeddingGenerator generator, int padToTokens)
    {
        if (item is not ContentRecord record)
            throw new InvalidOperationException("ContentIndexingStrategy encountered an unexpected item type.");

        async Task EnsureAsync(Func<List<float>> get, Action<List<float>> set, string? text)
        {
            if (get() is { Count: > 0 }) return;
            if (string.IsNullOrWhiteSpace(text))
            {
                set(new List<float>());
                return;
            }

            var embedding = await generator.GenerateEmbeddingAsync(text, padToTokens);
            if (embedding.Count == 0)
                throw new InvalidOperationException("Failed to generate embedding for content.");
            set(embedding);
        }

        // Keep the reindex bounded: item records use title/summary, chunks use
        // body, and FAQ records use the question lane. Do not embed the same
        // title/summary once per chunk.
        if (string.Equals(record.RecordType, "chunk", StringComparison.OrdinalIgnoreCase))
        {
            await EnsureAsync(() => record.BodyEmbedding, value => record.BodyEmbedding = value, record.Body);
            return;
        }

        if (string.Equals(record.RecordType, "faq", StringComparison.OrdinalIgnoreCase))
        {
            await EnsureAsync(() => record.QuestionEmbedding, value => record.QuestionEmbedding = value, record.Question);
            return;
        }

        await EnsureAsync(() => record.TitleEmbedding, value => record.TitleEmbedding = value, record.Title);
        await EnsureAsync(() => record.SummaryEmbedding, value => record.SummaryEmbedding = value, record.Summary);
        if (!string.IsNullOrWhiteSpace(record.Body))
        {
            await EnsureAsync(() => record.BodyEmbedding, value => record.BodyEmbedding = value, record.Body);
        }
    }

    public override string ComputeId(object item)
    {
        var record = (ContentRecord)item;
        if (!string.IsNullOrWhiteSpace(record.Id)) return record.Id;
        return IdHelper.Sha256($"{record.Title}:{record.Url}");
    }

    public override string ComputeContentHash(object item)
    {
        var record = (ContentRecord)item;
        if (!string.IsNullOrWhiteSpace(record.ContentHash)) return record.ContentHash;

        return IdHelper.Sha256(string.Join("|", new[]
        {
            record.Title,
            record.Summary,
            record.Body,
            record.Question,
            record.Answer
        }));
    }

    public override object BuildIndexDocument(object item)
    {
        var record = (ContentRecord)item;
        var document = new Dictionary<string, object?>
        {
            ["id"] = record.Id,
            ["doc_id"] = record.Id,
            ["record_type"] = record.RecordType,
            ["type"] = record.Type,
            ["title"] = record.Title,
            ["slug"] = record.Slug,
            ["url"] = record.Url,
            ["section"] = record.Section,
            ["anchor"] = record.Anchor,
            ["summary"] = record.Summary,
            ["body"] = record.Body,
            ["question"] = record.Question,
            ["answer"] = record.Answer,
            ["tags"] = record.Tags ?? new List<string>(),
            ["categories"] = record.Categories ?? new List<string>(),
            ["author"] = record.Author,
            ["image"] = record.Image,
            ["featured"] = record.Featured,
            ["tested_with"] = record.TestedWith,
            ["related_ids"] = record.RelatedIds ?? new List<string>(),
            ["source_repo"] = record.SourceRepo,
            ["source_path"] = record.SourcePath,
            ["content_hash"] = record.ContentHash
        };

        if (!string.IsNullOrWhiteSpace(record.PublishedAt))
            document["published_at"] = record.PublishedAt;
        if (!string.IsNullOrWhiteSpace(record.LastVerified))
            document["last_verified"] = record.LastVerified;

        // Omit empty vectors. OpenSearch rejects an empty knn_vector as a
        // zero-dimension vector. Each record type only populates its lane.
        if (record.TitleEmbedding is { Count: > 0 })
            document["title_embedding"] = record.TitleEmbedding;
        if (record.SummaryEmbedding is { Count: > 0 })
            document["summary_embedding"] = record.SummaryEmbedding;
        if (record.BodyEmbedding is { Count: > 0 })
            document["body_embedding"] = record.BodyEmbedding;
        if (record.QuestionEmbedding is { Count: > 0 })
            document["question_embedding"] = record.QuestionEmbedding;

        return document;
    }

    public override bool TryHydrateFromDocument(object item, JObject source)
    {
        if (item is not ContentRecord record || source is null) return false;

        var storedHash = source["content_hash"]?.Value<string>() ?? string.Empty;
        if (!string.IsNullOrWhiteSpace(storedHash) &&
            !string.Equals(storedHash, record.ContentHash, StringComparison.Ordinal))
        {
            return false;
        }

        record.TitleEmbedding = source[TitleVectorFieldName]?.ToObject<List<float>>() ?? new List<float>();
        record.SummaryEmbedding = source[SummaryVectorFieldName]?.ToObject<List<float>>() ?? new List<float>();
        record.BodyEmbedding = source[BodyVectorFieldName]?.ToObject<List<float>>() ?? new List<float>();
        record.QuestionEmbedding = source[QuestionVectorFieldName]?.ToObject<List<float>>() ?? new List<float>();

        return record.TitleEmbedding.Count > 0 ||
               record.SummaryEmbedding.Count > 0 ||
               record.BodyEmbedding.Count > 0 ||
               record.QuestionEmbedding.Count > 0;
    }

    public override QueryResultObj MapSearchHitToResult(Hit hit)
    {
        var metadata = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        if (!string.IsNullOrWhiteSpace(hit.Index)) metadata["index"] = hit.Index;

        var source = hit.Source?.ExtensionData;
        if (source != null)
        {
            foreach (var pair in source)
            {
                if (pair.Key.EndsWith("_embedding", StringComparison.OrdinalIgnoreCase)) continue;
                metadata[pair.Key] = pair.Value?.ToString() ?? string.Empty;
            }
        }

        string Get(string key) => metadata.TryGetValue(key, out var value) ? value : string.Empty;

        var input = !string.IsNullOrWhiteSpace(Get("title"))
            ? Get("title")
            : Get("question");
        var output = !string.IsNullOrWhiteSpace(Get("answer"))
            ? Get("answer")
            : !string.IsNullOrWhiteSpace(Get("summary"))
                ? Get("summary")
                : Get("body");

        return new QueryResultObj
        {
            Input = input,
            Output = output,
            Score = hit.Score,
            Metadata = metadata
        };
    }

    public override string GetIndexMapping(int dim) => $@"
{{
  ""settings"": {{ ""index"": {{ ""knn"": true }} }},
  ""mappings"": {{
    ""properties"": {{
      ""id"": {{ ""type"": ""keyword"" }},
      ""doc_id"": {{ ""type"": ""keyword"" }},
      ""record_type"": {{ ""type"": ""keyword"" }},
      ""type"": {{ ""type"": ""keyword"" }},
      ""title"": {{ ""type"": ""text"" }},
      ""slug"": {{ ""type"": ""keyword"" }},
      ""url"": {{ ""type"": ""keyword"" }},
      ""section"": {{ ""type"": ""text"" }},
      ""anchor"": {{ ""type"": ""keyword"" }},
      ""summary"": {{ ""type"": ""text"" }},
      ""body"": {{ ""type"": ""text"" }},
      ""question"": {{ ""type"": ""text"" }},
      ""answer"": {{ ""type"": ""text"" }},
      ""tags"": {{ ""type"": ""keyword"" }},
      ""categories"": {{ ""type"": ""keyword"" }},
      ""author"": {{ ""type"": ""keyword"" }},
      ""published_at"": {{ ""type"": ""date"", ""ignore_malformed"": true }},
      ""last_verified"": {{ ""type"": ""date"", ""ignore_malformed"": true }},
      ""image"": {{ ""type"": ""keyword"" }},
      ""featured"": {{ ""type"": ""boolean"" }},
      ""tested_with"": {{ ""type"": ""text"" }},
      ""related_ids"": {{ ""type"": ""keyword"" }},
      ""source_repo"": {{ ""type"": ""keyword"" }},
      ""source_path"": {{ ""type"": ""keyword"" }},
      ""content_hash"": {{ ""type"": ""keyword"" }},
      ""title_embedding"": {{ ""type"": ""knn_vector"", ""dimension"": {dim},
        ""method"": {{ ""name"": ""hnsw"", ""space_type"": ""l2"", ""engine"": ""faiss"" }} }},
      ""summary_embedding"": {{ ""type"": ""knn_vector"", ""dimension"": {dim},
        ""method"": {{ ""name"": ""hnsw"", ""space_type"": ""l2"", ""engine"": ""faiss"" }} }},
      ""body_embedding"": {{ ""type"": ""knn_vector"", ""dimension"": {dim},
        ""method"": {{ ""name"": ""hnsw"", ""space_type"": ""l2"", ""engine"": ""faiss"" }} }},
      ""question_embedding"": {{ ""type"": ""knn_vector"", ""dimension"": {dim},
        ""method"": {{ ""name"": ""hnsw"", ""space_type"": ""l2"", ""engine"": ""faiss"" }} }}
    }}
  }}
}}";
}

public class ContentRecord
{
    [JsonProperty("id")] public string Id { get; set; } = "";
    [JsonProperty("record_type")] public string RecordType { get; set; } = "";
    [JsonProperty("type")] public string Type { get; set; } = "";
    [JsonProperty("title")] public string Title { get; set; } = "";
    [JsonProperty("slug")] public string Slug { get; set; } = "";
    [JsonProperty("url")] public string Url { get; set; } = "";
    [JsonProperty("section")] public string Section { get; set; } = "";
    [JsonProperty("anchor")] public string Anchor { get; set; } = "";
    [JsonProperty("summary")] public string Summary { get; set; } = "";
    [JsonProperty("body")] public string Body { get; set; } = "";
    [JsonProperty("question")] public string Question { get; set; } = "";
    [JsonProperty("answer")] public string Answer { get; set; } = "";
    [JsonProperty("tags")] public List<string> Tags { get; set; } = new();
    [JsonProperty("categories")] public List<string> Categories { get; set; } = new();
    [JsonProperty("author")] public string Author { get; set; } = "";
    [JsonProperty("published_at")] public string PublishedAt { get; set; } = "";
    [JsonProperty("last_verified")] public string LastVerified { get; set; } = "";
    [JsonProperty("image")] public string Image { get; set; } = "";
    [JsonProperty("featured")] public bool Featured { get; set; }
    [JsonProperty("tested_with")] public string TestedWith { get; set; } = "";
    [JsonProperty("related_ids")] public List<string> RelatedIds { get; set; } = new();
    [JsonProperty("source_repo")] public string SourceRepo { get; set; } = "";
    [JsonProperty("source_path")] public string SourcePath { get; set; } = "";
    [JsonProperty("content_hash")] public string ContentHash { get; set; } = "";
    [JsonProperty("title_embedding")] public List<float> TitleEmbedding { get; set; } = new();
    [JsonProperty("summary_embedding")] public List<float> SummaryEmbedding { get; set; } = new();
    [JsonProperty("body_embedding")] public List<float> BodyEmbedding { get; set; } = new();
    [JsonProperty("question_embedding")] public List<float> QuestionEmbedding { get; set; } = new();
}

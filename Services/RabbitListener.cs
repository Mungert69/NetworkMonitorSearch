using RabbitMQ.Client;
using RabbitMQ.Client.Events;
using Microsoft.Extensions.Logging;
using System;
using System.Threading;
using System.Threading.Tasks;
using Newtonsoft.Json;
using System.Text;
using NetworkMonitor.Objects;
using NetworkMonitor.Objects.Repository;
using NetworkMonitor.Objects.ServiceMessage;
using NetworkMonitor.Utils.Helpers;

namespace NetworkMonitor.Search.Services
{
    public interface IRabbitListener
    {
        Task<ResultObj> CreateIndex(CreateIndexRequest createIndexRequest);
        Task<ResultObj> QueryIndex(QueryIndexRequest queryIndexRequest);
        Task<ResultObj> BlogAuthoringSearch(BlogAuthoringSearchRequest blogAuthoringSearchRequest);
        Task<ResultObj> QueryMemory(MemoryQueryRequest memoryQueryRequest);
        Task<ResultObj> QueryMemoryTurnWindow(MemoryTurnWindowRequest request);
        Task<ResultObj> QueryMemoryTurnRange(MemoryTurnRangeRequest request);
        Task<ResultObj> HistoryStore(HistoryStoreRequest historyStoreRequest);
        Task<ResultObj> CreateSnapshot(CreateSnapshotRequest createSnapshotRequest);
        Task Shutdown();
        Task<ResultObj> Setup();
        Task<ResultObj> Setup(CancellationToken cancellationToken);

    }

    public class RabbitListener : RabbitListenerBase, IRabbitListener
    {
        private readonly IOpenSearchService _openSearchService;
        private readonly IBackendMessageHmacService _backendMessageHmacService;
        private readonly ILlmMessageHmacService _llmMessageHmacService;

        public RabbitListener(IOpenSearchService openSearchService, ILogger<RabbitListenerBase> logger, SystemParams systemParams, IBackendMessageHmacService backendMessageHmacService, ILlmMessageHmacService llmMessageHmacService)
            : base(logger, DeriveSystemUrl(systemParams))
        {
            _openSearchService = openSearchService;
            _backendMessageHmacService = backendMessageHmacService;
            _llmMessageHmacService = llmMessageHmacService;
        }

        private static SystemUrl DeriveSystemUrl(SystemParams systemParams)
        {
            return systemParams.ThisSystemUrl;
        }

        protected override void InitRabbitMQObjs()
        {
            _rabbitMQObjs.Add(new RabbitMQObj()
            {
                ExchangeName = "createIndex",
                FuncName = "createIndex",
                MessageTimeout = 60000
            });

            _rabbitMQObjs.Add(new RabbitMQObj()
            {
                ExchangeName = "queryIndex",
                FuncName = "queryIndex",
                MessageTimeout = 60000
            });
            _rabbitMQObjs.Add(new RabbitMQObj()
            {
                ExchangeName = "blogAuthoringSearch",
                FuncName = "blogAuthoringSearch",
                Type = ExchangeType.Direct,
                MessageTimeout = 120000
            });
            _rabbitMQObjs.Add(new RabbitMQObj()
            {
                ExchangeName = "queryMemory",
                FuncName = "queryMemory",
                MessageTimeout = 60000
            });
            _rabbitMQObjs.Add(new RabbitMQObj()
            {
                ExchangeName = "queryMemoryTurnWindow",
                FuncName = "queryMemoryTurnWindow",
                MessageTimeout = 60000
            });
            _rabbitMQObjs.Add(new RabbitMQObj()
            {
                ExchangeName = "queryMemoryTurnRange",
                FuncName = "queryMemoryTurnRange",
                MessageTimeout = 60000
            });
            _rabbitMQObjs.Add(new RabbitMQObj()
            {
                ExchangeName = "historyStore",
                FuncName = "historyStore",
                MessageTimeout = 60000
            });

            _rabbitMQObjs.Add(new RabbitMQObj()
            {
                ExchangeName = "createSnapshot",
                FuncName = "createSnapshot",
                MessageTimeout = 60000
            });

        }

        protected override async Task<ResultObj> DeclareConsumers()
        {
            var result = new ResultObj();
            try
            {
                await Parallel.ForEachAsync(_rabbitMQObjs, async (rabbitMQObj, cancellationToken) =>
               {

                   if (rabbitMQObj.ConnectChannel != null)
                   {

                       rabbitMQObj.Consumer = new AsyncEventingBasicConsumer(rabbitMQObj.ConnectChannel);
                       await rabbitMQObj.ConnectChannel.BasicConsumeAsync(
                               queue: rabbitMQObj.QueueName,
                               autoAck: false,
                               consumer: rabbitMQObj.Consumer
                           );


                       switch (rabbitMQObj.FuncName)
                       {
                           case "createIndex":
                               await RegisterConsumerHandlerAsync(rabbitMQObj, 1, "createIndex", async (model, ea) =>
                               {
                                   result = await CreateIndex(ConvertToObject<CreateIndexRequest>(model, ea));
                               });
                               break;
                           case "queryIndex":
                               await RegisterConsumerHandlerAsync(rabbitMQObj, 1, "queryIndex", async (model, ea) =>
                               {
                                   result = await QueryIndex(ConvertToObject<QueryIndexRequest>(model, ea));
                               });
                               break;
                           case "blogAuthoringSearch":
                               await RegisterConsumerHandlerAsync(rabbitMQObj, 1, "blogAuthoringSearch", async (model, ea) =>
                               {
                                   result = await BlogAuthoringSearch(ConvertToObject<BlogAuthoringSearchRequest>(model, ea));
                               });
                               break;
                           case "createSnapshot":
                               await RegisterConsumerHandlerAsync(rabbitMQObj, 1, "createSnapshot", async (model, ea) =>
                               {
                                   result = await CreateSnapshot(ConvertToObject<CreateSnapshotRequest>(model, ea));
                               });
                               break;
                           case "queryMemory":
                               await RegisterConsumerHandlerAsync(rabbitMQObj, 1, "queryMemory", async (model, ea) =>
                               {
                                   result = await QueryMemory(ConvertToObject<MemoryQueryRequest>(model, ea));
                               });
                               break;
                           case "historyStore":
                               await RegisterConsumerHandlerAsync(rabbitMQObj, 1, "historyStore", async (model, ea) =>
                               {
                                   result = await HistoryStore(ConvertToObject<HistoryStoreRequest>(model, ea));
                               });
                               break;
                           case "queryMemoryTurnWindow":
                               await RegisterConsumerHandlerAsync(rabbitMQObj, 1, "queryMemoryTurnWindow", async (model, ea) =>
                               {
                                   result = await QueryMemoryTurnWindow(ConvertToObject<MemoryTurnWindowRequest>(model, ea));
                               });
                               break;
                           case "queryMemoryTurnRange":
                               await RegisterConsumerHandlerAsync(rabbitMQObj, 1, "queryMemoryTurnRange", async (model, ea) =>
                               {
                                   result = await QueryMemoryTurnRange(ConvertToObject<MemoryTurnRangeRequest>(model, ea));
                               });
                               break;
                       }

                   }
               });

                result.Success = true;
                result.Message = "Success: Declared all consumers.";
            }
            catch (Exception e)
            {
                result.Success = false;
                result.Message = $"Error: Failed to declare consumers. Error was: {e.Message}";
            }
            return result;
        }

        public async Task<ResultObj> CreateIndex(CreateIndexRequest? createIndexRequest)
        {
            var result = new ResultObj();
            result.Success = false;
            result.Message = "MessageAPI: CreateIndex: ";
            if (createIndexRequest == null)
            {
                result.Success = false;
                result.Message += "Error: createIndexRequest is null.";
                return result;
            }
            if (!await ValidateBackendHmacAsync(result, "createIndex", createIndexRequest)) return result;

            try
            {
                ResultObj createIndexResult;
                // Only allow bulk/directory mode, single-file indexing is not supported here anymore
                if (createIndexRequest.CreateFromJsonDataDir)
                {
                    createIndexResult = await _openSearchService.CreateIndicesFromDataDirAsync(createIndexRequest);
                }
                else
                {
                    createIndexResult = await _openSearchService.CreateIndexAsync(createIndexRequest);
                }
                result.Success = createIndexResult.Success;
                result.Message += createIndexResult.Message;

                _logger.LogInformation(result.Message);
            }
            catch (Exception e)
            {
                result.Success = false;
                result.Message += $"Error: Failed to create index. Error was: {e.Message}";
                _logger.LogError(result.Message);
            }
            return result;
        }

        public async Task<ResultObj> QueryIndex(QueryIndexRequest? queryIndexRequest)
        {
            var result = new ResultObj();
            result.Success = false;
            result.Message = "MessageAPI: QueryIndex: ";
            if (queryIndexRequest == null)
            {
                result.Success = false;
                result.Message += "Error: queryIndexRequest is null.";
                return result;
            }
            if (!await ValidateLlmHmacAsync(result, "queryIndex", queryIndexRequest, queryIndexRequest.AppID)) return result;

            try
            {
                // Call the OpenSearch service to query the index
                var queryIndexResult = await _openSearchService.QueryIndexAsync(queryIndexRequest);
                result.Success = queryIndexResult.Success;
                result.Message += queryIndexResult.Message;

                _logger.LogInformation(result.Message);
            }
            catch (Exception e)
            {
                result.Success = false;
                result.Message += $"Error: Failed to query index. Error was: {e.Message}";
                _logger.LogError(result.Message);
            }
            return result;
        }

        public async Task<ResultObj> BlogAuthoringSearch(BlogAuthoringSearchRequest? blogAuthoringSearchRequest)
        {
            var result = new ResultObj();
            result.Success = false;
            result.Message = "MessageAPI: BlogAuthoringSearch: ";
            if (blogAuthoringSearchRequest == null)
            {
                result.Message += "Error: blogAuthoringSearchRequest is null.";
                return result;
            }
            if (!await ValidateLlmHmacAsync(result, "blogAuthoringSearch", blogAuthoringSearchRequest, blogAuthoringSearchRequest.AppID))
                return result;

            try
            {
                var searchResult = await _openSearchService.BlogAuthoringSearchAsync(blogAuthoringSearchRequest);
                result.Success = searchResult.Success;
                result.Message += searchResult.Message;
                _logger.LogInformation(result.Message);
            }
            catch (Exception e)
            {
                result.Success = false;
                result.Message += $"Error: Failed blog authoring search. Error was: {e.Message}";
                _logger.LogError(result.Message);
            }
            return result;
        }

        public async Task<ResultObj> QueryMemory(MemoryQueryRequest? memoryQueryRequest)
        {
            var result = new ResultObj();
            result.Success = false;
            result.Message = "MessageAPI: QueryMemory: ";
            if (memoryQueryRequest == null)
            {
                result.Message += "Error: memoryQueryRequest is null.";
                return result;
            }
            if (!await ValidateLlmHmacAsync(result, "queryMemory", memoryQueryRequest, memoryQueryRequest.AppID)) return result;

            try
            {
                var queryMemoryResult = await _openSearchService.QueryMemoryAsync(memoryQueryRequest);
                result.Success = queryMemoryResult.Success;
                result.Message += queryMemoryResult.Message;
                _logger.LogInformation(result.Message);
            }
            catch (Exception e)
            {
                result.Success = false;
                result.Message += $"Error: Failed to query memory. Error was: {e.Message}";
                _logger.LogError(result.Message);
            }
            return result;
        }

        public async Task<ResultObj> HistoryStore(HistoryStoreRequest? historyStoreRequest)
        {
            var result = new ResultObj();
            result.Success = false;
            result.Message = "MessageAPI: HistoryStore: ";
            if (historyStoreRequest == null)
            {
                result.Message += "Error: historyStoreRequest is null.";
                return result;
            }
            if (!await ValidateLlmHmacAsync(result, "historyStore", historyStoreRequest)) return result;

            try
            {
                var historyResult = await _openSearchService.HistoryStoreAsync(historyStoreRequest);
                result.Success = historyResult.Success;
                result.Message += historyResult.Message;
                _logger.LogInformation(result.Message);
            }
            catch (Exception e)
            {
                result.Success = false;
                result.Message += $"Error: Failed to process history store message. Error was: {e.Message}";
                _logger.LogError(result.Message);
            }

            return result;
        }

        public async Task<ResultObj> QueryMemoryTurnWindow(MemoryTurnWindowRequest? request)
        {
            var result = new ResultObj();
            result.Success = false;
            result.Message = "MessageAPI: QueryMemoryTurnWindow: ";
            if (request == null)
            {
                result.Message += "Error: request is null.";
                return result;
            }
            if (!await ValidateLlmHmacAsync(result, "queryMemoryTurnWindow", request, request.AppID)) return result;

            try
            {
                var queryResult = await _openSearchService.QueryMemoryTurnWindowAsync(request);
                result.Success = queryResult.Success;
                result.Message += queryResult.Message;
                _logger.LogInformation(result.Message);
            }
            catch (Exception e)
            {
                result.Success = false;
                result.Message += $"Error: Failed to query memory turn window. Error was: {e.Message}";
                _logger.LogError(result.Message);
            }
            return result;
        }

        public async Task<ResultObj> QueryMemoryTurnRange(MemoryTurnRangeRequest? request)
        {
            var result = new ResultObj();
            result.Success = false;
            result.Message = "MessageAPI: QueryMemoryTurnRange: ";
            if (request == null)
            {
                result.Message += "Error: request is null.";
                return result;
            }
            if (!await ValidateLlmHmacAsync(result, "queryMemoryTurnRange", request, request.AppID)) return result;

            try
            {
                var queryResult = await _openSearchService.QueryMemoryTurnRangeAsync(request);
                result.Success = queryResult.Success;
                result.Message += queryResult.Message;
                _logger.LogInformation(result.Message);
            }
            catch (Exception e)
            {
                result.Success = false;
                result.Message += $"Error: Failed to query memory turn range. Error was: {e.Message}";
                _logger.LogError(result.Message);
            }
            return result;
        }

        public async Task<ResultObj> CreateSnapshot(CreateSnapshotRequest? createSnapshotRequest)
        {
            var result = new ResultObj();
            result.Success = false;
            result.Message = "MessageAPI: CreateSnapshot: ";
            if (createSnapshotRequest == null)
            {
                result.Success = false;
                result.Message += "Error: createSnapshotRequest is null.";
                return result;
            }
            if (!await ValidateBackendHmacAsync(result, "createSnapshot", createSnapshotRequest)) return result;

            try
            {
                // Call the OpenSearch service to create the snapshot
                var createSnapshotResult = await _openSearchService.CreateSnapshotAsync(
                    createSnapshotRequest.SnapshotRepo,
                    createSnapshotRequest.SnapshotName,
                    createSnapshotRequest.Indices
                );
                result.Success = createSnapshotResult.Success;
                result.Message += createSnapshotResult.Message;

                _logger.LogInformation(result.Message);
            }
            catch (Exception e)
            {
                result.Success = false;
                result.Message += $"Error: Failed to create snapshot. Error was: {e.Message}";
                _logger.LogError(result.Message);
            }
            return result;
        }

        private async Task<bool> ValidateBackendHmacAsync(ResultObj result, string operation, IBackendSignedMessage message)
        {
            if (MessageSecurityPolicyRegistry.Requires(operation, operation, MessageProtection.BackendHmac) &&
                await _backendMessageHmacService.VerifyAsync(operation, operation, message).ConfigureAwait(false))
            {
                return true;
            }

            result.Success = false;
            result.Message += $"Error: Invalid backend HMAC for {operation}.";
            _logger.LogWarning("Rejected RabbitMQ operation {Operation}: invalid backend HMAC.", operation);
            return false;
        }

        private Task<bool> ValidateLlmHmacAsync(ResultObj result, string operation, IBackendSignedMessage message) =>
            ValidateLlmHmacAsync(result, operation, message, operation);

        private async Task<bool> ValidateLlmHmacAsync(ResultObj result, string operation, IBackendSignedMessage message, string target)
        {
            if (MessageSecurityPolicyRegistry.Requires(operation, target, MessageProtection.LlmHmac) &&
                await _llmMessageHmacService.VerifyAsync(operation, target, message).ConfigureAwait(false))
            {
                return true;
            }

            result.Success = false;
            result.Message += $"Error: Invalid LLM-domain HMAC for {operation}.";
            _logger.LogWarning("Rejected RabbitMQ operation {Operation}: invalid LLM-domain HMAC.", operation);
            return false;
        }

    }


}

import type {
  CanonicalFinishReason,
  CanonicalMessage,
  CanonicalModelEvent,
  CanonicalModelRequest,
  CanonicalModelResponse,
  MultimodalConstraints,
  ModelCapabilities,
  ModelRuntime,
} from "../../src/model/index.js";

export type FakeModelResponderInput = {
  request: CanonicalModelRequest;
  lastUserMessage: string;
  userMessages: string[];
  assistantMessages: string[];
};

export type FakeModelResponderOutput = {
  text: string;
  finishReason?: CanonicalFinishReason;
  usage?: CanonicalModelResponse["usage"];
};

export type FakeModelRuntimeOptions = {
  responder: (input: FakeModelResponderInput) => FakeModelResponderOutput | Promise<FakeModelResponderOutput>;
  capabilities?: Partial<ModelCapabilities>;
  multimodal?: Partial<MultimodalConstraints>;
};

const DEFAULT_CAPABILITIES: ModelCapabilities = {
  supportsToolUse: false,
  supportsStreaming: true,
  supportsParallelToolCalls: false,
  supportsThinking: false,
  supportsJsonSchema: false,
  supportsSystemPrompt: true,
  supportsPromptCache: false,
  maxContextTokens: 32_768,
  maxOutputTokens: 4_096,
};

const DEFAULT_MULTIMODAL: MultimodalConstraints = {
  input: ["text"],
};

export function createFakeModelRuntime(options: FakeModelRuntimeOptions): ModelRuntime {
  const capabilities: ModelCapabilities = {
    ...DEFAULT_CAPABILITIES,
    ...(options.capabilities ?? {}),
  };
  const multimodal: MultimodalConstraints = {
    ...DEFAULT_MULTIMODAL,
    ...(options.multimodal ?? {}),
  };

  return {
    async *stream(request: CanonicalModelRequest): AsyncIterable<CanonicalModelEvent> {
      const response = await resolveResponse(request, options.responder);
      yield {
        type: "request_started",
        provider: request.provider,
        model: request.model,
      };
      yield {
        type: "message_start",
        role: "assistant",
      };
      if (response.text.length > 0) {
        yield {
          type: "text_delta",
          text: response.text,
        };
      }
      yield {
        type: "message_end",
        finishReason: response.finishReason ?? "stop",
      };
      yield {
        type: "usage",
        usage: response.usage ?? {
          inputTokens: estimateTokens(request.messages),
          outputTokens: estimateTokensFromText(response.text),
          totalTokens: estimateTokens(request.messages) + estimateTokensFromText(response.text),
        },
      };
    },
    async complete(request: CanonicalModelRequest): Promise<CanonicalModelResponse> {
      const response = await resolveResponse(request, options.responder);
      return {
        role: "assistant",
        content: [{ type: "text", text: response.text }],
        finishReason: response.finishReason ?? "stop",
        usage: response.usage,
      };
    },
    getCapabilities(): ModelCapabilities {
      return capabilities;
    },
    getMultimodal(): MultimodalConstraints {
      return multimodal;
    },
  };
}

async function resolveResponse(
  request: CanonicalModelRequest,
  responder: FakeModelRuntimeOptions["responder"],
): Promise<FakeModelResponderOutput> {
  const userMessages = flattenMessagesByRole(request.messages, "user");
  const assistantMessages = flattenMessagesByRole(request.messages, "assistant");
  return responder({
    request,
    lastUserMessage: userMessages.at(-1) ?? "",
    userMessages,
    assistantMessages,
  });
}

function flattenMessagesByRole(messages: CanonicalMessage[], role: "user" | "assistant"): string[] {
  return messages
    .filter((message) => message.role === role)
    .map((message) =>
      message.content
        .map((block) => {
          if (block.type === "text") return block.text;
          if (block.type === "tool_result") {
            return block.content
              .map((item) => (item.type === "text" ? item.text : `[${item.type}]`))
              .join("\n");
          }
          if (block.type === "tool_result_reference") return block.preview;
          return "";
        })
        .filter(Boolean)
        .join("\n"),
    );
}

function estimateTokens(messages: CanonicalMessage[]): number {
  const chars = messages
    .flatMap((message) => message.content)
    .reduce((total, block) => total + ("text" in block ? block.text.length : 0), 0);
  return Math.max(1, Math.ceil(chars / 4));
}

function estimateTokensFromText(text: string): number {
  return Math.max(1, Math.ceil(text.length / 4));
}

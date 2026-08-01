package io.quarkiverse.langchain4j.test.toolresolution;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.util.function.Supplier;

import jakarta.enterprise.context.ApplicationScoped;
import jakarta.enterprise.context.control.ActivateRequestContext;

import org.jboss.shrinkwrap.api.ShrinkWrap;
import org.jboss.shrinkwrap.api.spec.JavaArchive;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.RegisterExtension;

import dev.langchain4j.agent.tool.Tool;
import dev.langchain4j.agent.tool.ToolExecutionRequest;
import dev.langchain4j.data.message.AiMessage;
import dev.langchain4j.model.chat.StreamingChatModel;
import dev.langchain4j.model.chat.request.ChatRequest;
import dev.langchain4j.model.chat.response.ChatResponse;
import dev.langchain4j.model.chat.response.StreamingChatResponseHandler;
import dev.langchain4j.model.output.FinishReason;
import dev.langchain4j.model.output.TokenUsage;
import dev.langchain4j.service.AiServices;
import dev.langchain4j.service.TokenStream;
import io.quarkiverse.langchain4j.RegisterAiService;
import io.quarkus.test.QuarkusUnitTest;

/**
 * Methods returning {@link TokenStream} are served by upstream's {@code AiServiceStreamingResponseHandler}, which
 * reads the round trip limit from the {@code ToolService} instead of from the Quarkus context, so the limit set on
 * the builder has to be propagated there as well.
 */
public class ProgrammaticMaxToolCallingRoundTripsStreamingTest {

    @RegisterExtension
    static final QuarkusUnitTest unitTest = new QuarkusUnitTest()
            .setArchiveProducer(() -> ShrinkWrap.create(JavaArchive.class)
                    .addClasses(Tools.class, StreamingModelSupplier.class));

    static int modelInvocations = 0;

    static StreamingChatModel streamingChatModel = new StreamingChatModel() {
        @Override
        public void doChat(ChatRequest chatRequest, StreamingChatResponseHandler handler) {
            modelInvocations++;
            ToolExecutionRequest toolExecutionRequest = ToolExecutionRequest.builder()
                    .name("dummy")
                    .id("dummy-" + modelInvocations)
                    .arguments("{}")
                    .build();
            handler.onCompleteResponse(ChatResponse.builder()
                    .aiMessage(AiMessage.from(toolExecutionRequest))
                    .tokenUsage(new TokenUsage(42, 42))
                    .finishReason(FinishReason.TOOL_EXECUTION)
                    .build());
        }
    };

    @RegisterAiService(tools = Tools.class, streamingChatLanguageModelSupplier = StreamingModelSupplier.class)
    public interface StreamingAssistant {
        TokenStream chat(String message);
    }

    public static class StreamingModelSupplier implements Supplier<StreamingChatModel> {
        @Override
        public StreamingChatModel get() {
            return streamingChatModel;
        }
    }

    @ApplicationScoped
    public static class Tools {

        @Tool
        public String dummy(String message) {
            return "ok";
        }
    }

    @Test
    @ActivateRequestContext
    public void testProgrammaticMaxToolCallingRoundTripsOnTokenStream() {
        modelInvocations = 0;

        StreamingAssistant assistant = AiServices.builder(StreamingAssistant.class)
                .streamingChatModel(streamingChatModel)
                .tools(new Tools())
                .maxToolCallingRoundTrips(3)
                .build();

        assertThatThrownBy(() -> assistant.chat("blabla")
                .onPartialResponse(ignored -> {
                })
                .onCompleteResponse(ignored -> {
                })
                .onError(ignored -> {
                })
                .start())
                .hasMessageContaining("exceeded 3 tool calling round trips");

        // the initial request plus the 3 allowed round trips
        assertThat(modelInvocations).isEqualTo(4);
    }
}

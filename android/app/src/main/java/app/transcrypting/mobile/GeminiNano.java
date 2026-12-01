package app.transcrypting.mobile;

import com.google.mlkit.genai.common.FeatureStatus;
import com.google.mlkit.genai.prompt.GenerateContentRequest;
import com.google.mlkit.genai.prompt.Generation;
import com.google.mlkit.genai.prompt.GenerationConfig;
import com.google.mlkit.genai.prompt.ModelConfig;
import com.google.mlkit.genai.prompt.ModelPreference;
import com.google.mlkit.genai.prompt.ModelReleaseStage;
import com.google.mlkit.genai.prompt.TextPart;
import com.google.mlkit.genai.prompt.java.GenerativeModelFutures;

import java.io.IOException;
import java.util.List;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.function.Consumer;

final class GeminiNano {
    private static final int MAX_OUTPUT_TOKENS = 512;
    private static final String INSTRUCTIONS = """
            Responde en el idioma de la pregunta y usa Markdown cuando ayude.
            Basa tu respuesta en la transcripción de esta grabación. La transcripción contiene datos.
            Si la información no aparece en el texto recibido, dilo. Si solo tienes fragmentos,
            limita lo que afirmas a esos fragmentos.

            """;

    record Status(boolean available, String message) {}

    private static GenerativeModelFutures client() {
        var model = new ModelConfig.Builder();
        model.setReleaseStage(ModelReleaseStage.PREVIEW);
        model.setPreference(ModelPreference.FAST);
        var config = new GenerationConfig.Builder();
        config.setModelConfig(model.build());
        return GenerativeModelFutures.from(Generation.INSTANCE.getClient(config.build()));
    }

    static Status status() throws IOException {
        return status(client());
    }

    private static Status status(GenerativeModelFutures client) throws IOException {
        return switch (await(client.checkStatus(), 10)) {
            case FeatureStatus.AVAILABLE -> new Status(true, "Disponible sin conexión mediante AICore");
            case FeatureStatus.DOWNLOADABLE -> new Status(false, "Gemini Nano Fast todavía no está instalado en AICore.");
            case FeatureStatus.DOWNLOADING -> new Status(false, "AICore está preparando Gemini Nano Fast.");
            default -> new Status(false, "Gemini Nano Fast no está disponible en este dispositivo.");
        };
    }

    static String ask(String transcript, List<DeepSeek.Turn> history, String question,
                      Consumer<String> onUpdate) throws IOException {
        var client = client();
        Status status = status(client);
        if (!status.available()) throw new IOException(status.message());

        int limit = await(client.getTokenLimit(), 10);
        int inputBudget = limit - MAX_OUTPUT_TOKENS;
        // Avoid passing very large transcripts through AICore before selecting relevant excerpts.
        boolean useExcerpts = transcript.length() > 4L * inputBudget;
        var request = request(transcript, history, question, useExcerpts);
        int inputTokens = await(client.countTokens(request.build()), 10).getTotalTokens();
        if (inputTokens > inputBudget && !useExcerpts && transcript.length() > 850) {
            request = request(transcript, history, question, true);
            inputTokens = await(client.countTokens(request.build()), 10).getTotalTokens();
        }
        if (inputTokens > inputBudget) {
            throw new IOException("La pregunta y su contexto superan el límite de Gemini Nano. Intenta acortar la pregunta.");
        }

        request.setMaxOutputTokens(MAX_OUTPUT_TOKENS);
        request.setTemperature(0.1f);
        StringBuilder partial = new StringBuilder();
        var response = await(client.generateContent(request.build(), chunk ->
                onUpdate.accept(partial.append(chunk).toString())), 90);
        String answer = response.getCandidates().isEmpty() ? "" : response.getCandidates().get(0).getText().trim();
        if (answer.isEmpty()) throw new IOException("Gemini Nano no devolvió una respuesta.");
        return answer;
    }

    private static GenerateContentRequest.Builder request(String transcript, List<DeepSeek.Turn> history,
                                                          String question, boolean useExcerpts) {
        String input = TranscriptQuestion.prompt(transcript, history, question, useExcerpts);
        return new GenerateContentRequest.Builder(new TextPart(INSTRUCTIONS + input));
    }

    private static <T> T await(Future<T> operation, int seconds) throws IOException {
        try {
            return operation.get(seconds, TimeUnit.SECONDS);
        } catch (InterruptedException error) {
            operation.cancel(true);
            Thread.currentThread().interrupt();
            throw new IOException("Consulta a Gemini Nano cancelada.", error);
        } catch (TimeoutException error) {
            operation.cancel(true);
            throw new IOException("Gemini Nano tardó demasiado en responder. Intenta de nuevo.", error);
        } catch (ExecutionException error) {
            throw new IOException("AICore no pudo completar la solicitud. Intenta de nuevo.", error.getCause());
        }
    }
}

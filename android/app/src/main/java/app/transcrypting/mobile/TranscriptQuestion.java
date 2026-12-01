package app.transcrypting.mobile;

import java.text.Normalizer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.regex.Pattern;
import java.util.stream.Collectors;

final class TranscriptQuestion {
    static final int MAX_TRANSCRIPT_CHARS = 5_000;
    static final int MAX_QUESTION_CHARS = 700;
    private static final int EXCERPT_CHARS = 850;
    private static final int MAX_EXCERPTS = 5;
    private static final Pattern MARKS = Pattern.compile("\\p{M}+");
    private static final Pattern WORD = Pattern.compile("[\\p{L}\\p{N}]+");
    private static final Set<String> STOP_WORDS = new HashSet<>(Arrays.asList("sobre", "cual", "cuales", "donde", "cuando",
            "como", "para", "quien", "quienes", "dijo", "dice", "habla", "audio", "grabacion",
            "transcripcion", "menciona", "mencionan", "what", "when", "which", "where", "about"));

    static String prompt(String transcript, List<DeepSeek.Turn> history, String question) {
        return prompt(transcript, history, question, transcript.length() > MAX_TRANSCRIPT_CHARS);
    }

    static String prompt(String transcript, List<DeepSeek.Turn> history, String question, boolean useExcerpts) {
        StringBuilder input = new StringBuilder("Transcripción");
        if (!useExcerpts) {
            input.append(":\n").append(transcript);
        } else {
            Set<String> keywords = terms(question);
            if (keywords.isEmpty() && !history.isEmpty()) {
                keywords = terms(history.get(history.size() - 1).question());
            }
            input.append(" (fragmentos):\n").append(excerpts(transcript, keywords));
        }
        if (!history.isEmpty()) {
            DeepSeek.Turn latest = history.get(history.size() - 1);
            input.append("\n\nPregunta anterior: ").append(clip(latest.question(), 350))
                    .append("\nRespuesta anterior: ").append(clip(latest.answer(), 500));
        }
        return input.append("\n\nPregunta actual: ").append(question).toString();
    }

    private static String excerpts(String text, Set<String> keywords) {
        record Excerpt(int start, int end, int score) {}
        var chunks = new ArrayList<Excerpt>();
        int start = 0;
        while (start < text.length()) {
            int end = Math.min(start + EXCERPT_CHARS, text.length());
            if (end < text.length()) {
                int space = text.lastIndexOf(' ', end);
                if (space > start + EXCERPT_CHARS / 2) end = space + 1;
                if (Character.isLowSurrogate(text.charAt(end))) end--;
            }
            Set<String> words = terms(text.substring(start, end));
            words.retainAll(keywords);
            chunks.add(new Excerpt(start, end, words.size()));
            start = end;
        }

        List<Excerpt> chosen = chunks.stream().filter(chunk -> chunk.score() > 0)
                .sorted(Comparator.comparingInt(Excerpt::score).reversed())
                .limit(MAX_EXCERPTS).collect(Collectors.toList());
        var selected = new HashSet<>(chosen);
        int sampleCount = Math.min(MAX_EXCERPTS, chunks.size());
        for (int i = 0; i < sampleCount && selected.size() < MAX_EXCERPTS; i++) {
            selected.add(chunks.get(i * (chunks.size() - 1) / Math.max(1, sampleCount - 1)));
        }
        var excerpts = new StringBuilder();
        selected.stream().sorted(Comparator.comparingInt(Excerpt::start)).forEach(chunk ->
                excerpts.append(text, chunk.start(), chunk.end()).append("\n\n"));
        return excerpts.toString().trim();
    }

    private static Set<String> terms(String text) {
        String normalized = MARKS.matcher(Normalizer.normalize(text.toLowerCase(Locale.ROOT),
                Normalizer.Form.NFD)).replaceAll("");
        var terms = new HashSet<String>();
        var words = WORD.matcher(normalized);
        while (words.find()) {
            String word = words.group();
            if ((word.length() >= 4 || Character.isDigit(word.charAt(0))) && !STOP_WORDS.contains(word)) {
                terms.add(word);
            }
        }
        return terms;
    }

    private static String clip(String text, int limit) {
        if (text.length() <= limit) return text;
        return text.substring(0, Character.isLowSurrogate(text.charAt(limit)) ? limit - 1 : limit);
    }
}

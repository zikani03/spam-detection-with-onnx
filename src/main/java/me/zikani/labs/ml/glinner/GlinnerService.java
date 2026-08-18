package me.zikani.labs.ml.glinner;

import ai.djl.huggingface.tokenizers.Encoding;
import ai.djl.huggingface.tokenizers.HuggingFaceTokenizer;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import jakarta.annotation.PreDestroy;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Service;

import java.io.IOException;
import java.nio.LongBuffer;
import java.nio.file.Paths;
import java.util.*;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

@Service
public class GlinnerService implements GlinnerEntityExtractionService {
    private final static Logger LOG = LoggerFactory.getLogger(GlinnerService.class);
    private final HuggingFaceTokenizer tokenizer;
    private final OrtEnvironment env;
    private final OrtSession session;
    public static final List<String> DEFAULT_SUPPORTED_LABELS = Arrays.asList("person", "company", "organization", "city", "date", "product", "location");

    private static final int MAX_WIDTH = 8;
    private static final float THRESHOLD = 0.5f;

    // Word Splitter Pattern mirroring GLiNER2's WORD_RE python regex exactly
    private static final Pattern WORD_RE = Pattern.compile(
            "(?:https?://[^\\s]+|www\\.[^\\s]+)" +
                    "|[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}" +
                    "|@[a-zA-Z0-9_]+" +
                    "|\\w+(?:[-_]\\w+)*" +
                    "|\\S"
    );

    public static class WordItem {
        public String text;
        public int start;
        public int end;

        public WordItem(String text, int start, int end) {
            this.text = text;
            this.start = start;
            this.end = end;
        }
    }

    public static class Entity {
        public String text;
        public String label;
        public int start;
        public int end;
        public float score;

        public Entity(String text, String label, int start, int end, float score) {
            this.text = text;
            this.label = label;
            this.start = start;
            this.end = end;
            this.score = score;
        }

        @Override
        public String toString() {
            return String.format("Entity{text='%s', label='%s', span=[%d, %d], score=%.4f}", text, label, start, end, score);
        }
    }

    public GlinnerService() throws IOException, OrtException {
        String modelPath = "./models/glinner/model.onnx";
        String tokenizerPath = "./models/glinner/tokenizer.json";

        this.env = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions options = new OrtSession.SessionOptions();
        options.setInterOpNumThreads(2);

        // DJL Tokenizer builder initialization
        this.tokenizer = HuggingFaceTokenizer.builder()
                .optPadding(false)
                .optTruncation(false)
                .optTokenizerPath(Paths.get(tokenizerPath))
                .build();

        this.session = env.createSession(modelPath, options);
    }

    @Override
    public GlinnerResponse extractEntities(Request request, Set<String> labels) {
        return new GlinnerResponse(runInference(request.content(), labels.stream().toList()));
    }

    private List<WordItem> splitWords(String text) {
        List<WordItem> words = new ArrayList<>();
        Matcher matcher = WORD_RE.matcher(text);
        while (matcher.find()) {
            words.add(new WordItem(matcher.group().toLowerCase(), matcher.start(), matcher.end()));
        }
        return words;
    }

    public List<Entity> runInference(String text, List<String> labels) {
        try {
            List<WordItem> words = splitWords(text);

            // 1. Build structural schema tokens prefix
            List<String> schemaTokens = new ArrayList<>(Arrays.asList("(", "[P]", "entities", "("));
            for (String label : labels) {
                schemaTokens.add("[E]");
                schemaTokens.addAll(Arrays.asList(label.split("\\s+")));
            }
            schemaTokens.add(")");
            schemaTokens.add(")");

            // 2. Build pre-tokenized full sequence array
            List<String> fullSequence = new ArrayList<>(schemaTokens);
            fullSequence.add("[SEP_TEXT]");
            for (WordItem w : words) {
                fullSequence.add(w.text);
            }

            // Convert to explicit array format for HuggingFace pretokenized encoder
            String[] sequenceArray = fullSequence.toArray(new String[0]);

            // Encode using pretokenization options
            Encoding encoding = tokenizer.encode(sequenceArray);
            long[] inputIds = encoding.getIds();
            long[] attentionMask = encoding.getAttentionMask();
            long[] wordIds = encoding.getWordIds(); // token positions mapped back to sequence indexes

            int numSchemaWords = schemaTokens.size() + 1; // Includes [SEP_TEXT]
            long sequenceLength = inputIds.length;

            long[] batchShape = new long[]{1, sequenceLength};

            // 3. Build text_positions: Find the first token index for each text word
            int numWords = words.size();
            long[] textPositionsArr = new long[numWords];
            for (int wordIdx = 0; wordIdx < numWords; wordIdx++) {
                int targetFullWordIdx = numSchemaWords + wordIdx;
                int firstToken = -1;
                for (int tokPos = 0; tokPos < wordIds.length; tokPos++) {
                    if (wordIds[tokPos] == targetFullWordIdx) {
                        firstToken = tokPos;
                        break;
                    }
                }
                textPositionsArr[wordIdx] = firstToken;
            }

            // 4. Build schema_positions: Identify positions for [P] and [E] elements
            List<Long> schemaPosList = new ArrayList<>();
            for (int i = 0; i < schemaTokens.size(); i++) {
                String tok = schemaTokens.get(i);
                if (tok.equals("[P]") || tok.equals("[E]")) {
                    for (int tokPos = 0; tokPos < wordIds.length; tokPos++) {
                        if (wordIds[tokPos] == i) {
                            schemaPosList.add((long) tokPos);
                            break;
                        }
                    }
                }
            }
            long[] schemaPositionsArr = new long[schemaPosList.size()];
            for (int i = 0; i < schemaPosList.size(); i++) {
                schemaPositionsArr[i] = schemaPosList.get(i);
            }

            // 5. Build span_idx array matching [1, numWords * MAX_WIDTH, 2]
            int totalSpansCount = numWords * MAX_WIDTH;
            long[] spanIdxArr = new long[totalSpansCount * 2];
            int spanCounter = 0;

            for (int start = 0; start < numWords; start++) {
                for (int width = 1; width <= MAX_WIDTH; width++) {
                    int end = start + width;
                    if (end <= numWords) {
                        spanIdxArr[spanCounter * 2] = start;
                        spanIdxArr[spanCounter * 2 + 1] = end - 1;
                    } else {
                        // Padding out boundaries
                        spanIdxArr[spanCounter * 2] = 0;
                        spanIdxArr[spanCounter * 2 + 1] = 0;
                    }
                    spanCounter++;
                }
            }
            long[] spanIdxShape = new long[]{1, totalSpansCount, 2};

            // Instantiate ONNX Tensors matching requirements
            try (OnnxTensor inputIdsTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(inputIds), batchShape);
                 OnnxTensor attentionMaskTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(attentionMask), batchShape);
                 OnnxTensor textPositionsTensor = OnnxTensor.createTensor(env, textPositionsArr);
                 OnnxTensor schemaPositionsTensor = OnnxTensor.createTensor(env, schemaPositionsArr);
                 OnnxTensor spanIdxTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(spanIdxArr), spanIdxShape)) {

                Map<String, OnnxTensor> inputs = new HashMap<>();
                inputs.put("input_ids", inputIdsTensor);
                inputs.put("attention_mask", attentionMaskTensor);
                inputs.put("text_positions", textPositionsTensor);
                inputs.put("schema_positions", schemaPositionsTensor);
                inputs.put("span_idx", spanIdxTensor);

                try (OrtSession.Result results = session.run(inputs)) {
                    // Extract the 4D matrix score structure: [1][num_fields][num_words][max_width]
                    float[][][][] spanScores = (float[][][][]) results.get(0).getValue();
                    return decodeEntities(spanScores, words, labels, text);
                }
            }
        } catch (OrtException e) {
            throw new RuntimeException("GLiNER2 Inference failed", e);
        }
    }

    private List<Entity> decodeEntities(float[][][][] spanScores, List<WordItem> words, List<String> labels, String text) {
        List<Entity> entities = new ArrayList<>();
        float[][][] scores = spanScores[0]; // drop batch dimension -> [num_fields][num_words][max_width]

        int numFields = scores.length;
        int numWords = scores[0].length;
        int maxWidthDimensions = scores[0][0].length;

        for (int fieldIdx = 0; fieldIdx < numFields; fieldIdx++) {
            String label = labels.get(fieldIdx);

            for (int start = 0; start < numWords; start++) {
                for (int widthIdx = 0; widthIdx < maxWidthDimensions; widthIdx++) {
                    float score = scores[fieldIdx][start][widthIdx];

                    if (score >= THRESHOLD) {
                        int end = start + widthIdx; // inclusive index calculation
                        if (end >= words.size()) {
                            continue;
                        }

                        int charStart = words.get(start).start;
                        int charEnd = words.get(end).end;

                        if (charStart < text.length() && charEnd <= text.length() && charStart < charEnd) {
                            String entityText = text.substring(charStart, charEnd);
                            entities.add(new Entity(entityText, label, charStart, charEnd, score));
                        }
                    }
                }
            }
        }

        // Sort entities by character position sequence
        entities.sort((e1, e2) -> {
            if (e1.start != e2.start) {
                return Integer.compare(e1.start, e2.start);
            }
            return Integer.compare(e1.end, e2.end);
        });

        return entities;
    }

    @PreDestroy
    public void cleanUp() {
        try {
            if (session != null) session.close();
            if (env != null) env.close();
            if (tokenizer != null) tokenizer.close();
            LOG.info("GLiNER resources closed safely.");
        } catch (OrtException e) {
            LOG.error("Failed to safely close ONNX resources during shutdown", e);
        }
    }
}
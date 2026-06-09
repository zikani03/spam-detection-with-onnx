package me.zikani.labs.ml.glinner;

import ai.djl.huggingface.tokenizers.Encoding;
import ai.djl.huggingface.tokenizers.HuggingFaceTokenizer;
import ai.djl.huggingface.tokenizers.jni.CharSpan;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import jakarta.annotation.PreDestroy;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;

import java.io.IOException;
import java.nio.LongBuffer;
import java.nio.file.Paths;
import java.util.*;

@Service
public class GlinnerService implements GlinnerEntityExtractionService {
    private final static Logger LOG = LoggerFactory.getLogger(GlinnerService.class);
    private final HuggingFaceTokenizer tokenizer;
    private final OrtEnvironment env;
    private final OrtSession session;
    private final List<String> labels = Arrays.asList("person", "company", "product", "location");

    public GlinnerService(
            /*
            @Value("${model.path:-./models/glinner/model.onnx}") String modelPath,
            @Value("${tokenizer.path:-./models/glinner/tokenizer.json}") String tokenizerPath
             */
            ) throws IOException, OrtException {
        String modelPath = "./models/glinner/model.onnx";
        String tokenizerPath = "./models/glinner/tokenizer.json";
        this.env = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions options = new OrtSession.SessionOptions();
        options.setInterOpNumThreads(2);

        this.tokenizer = HuggingFaceTokenizer.builder()
                .optPadding(true)
                .optTruncation(true)
                .optTokenizerPath(Paths.get(tokenizerPath))
                .build();

        // Fixed: Use the variables initialized above instead of recreating local duplicates
        this.session = env.createSession(modelPath, options);
    }

    @Override
    public GlinnerResponse extractEntities(Request request, String[] strings) {
        return new GlinnerResponse(runInference(request.content()));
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

    public List<Entity> runInference(String text) {
        try {
            StringBuilder promptBuilder = new StringBuilder();
            for (String label : labels) {
                promptBuilder.append("<<").append(label).append(">> ");
            }
            String fullInputText = promptBuilder.toString() + text;

            Encoding encoding = tokenizer.encode(fullInputText);
            long[] inputIds = encoding.getIds();
            long[] attentionMask = encoding.getAttentionMask();

            long sequenceLength = inputIds.length;
            long[] batchShape = new long[]{1, sequenceLength};
            long[] lengthShape = new long[]{1, 1};

            long[] textLengthsArr = new long[]{ sequenceLength };

            long[] wordsMaskArr = new long[(int) sequenceLength];
            Arrays.fill(wordsMaskArr, 1L);

            // --- DYNAMIC SPAN GENERATION ---
            int maxSpanLength = 12; // GLiNER architecture standard default window limit
            List<int[]> validSpans = new ArrayList<>();

            for (int i = 0; i < sequenceLength; i++) {
                for (int j = i; j < Math.min(sequenceLength, i + maxSpanLength); j++) {
                    validSpans.add(new int[]{i, j});
                }
            }

            int numSpans = validSpans.size();

            // Flattened flat arrays for ONNX bindings
            long[] spanIdxArr = new long[numSpans * 2];
            //boolean[] spanMaskArr = new boolean[numSpans]; // GLiNER expects explicit TYPE_BOOL

            for (int k = 0; k < numSpans; k++) {
                int[] span = validSpans.get(k);
                spanIdxArr[k * 2] = span[0];
                spanIdxArr[k * 2 + 1] = span[1];
                //spanMaskArr[k] = true; // All generated spans inside these boundaries are true
            }

            long[] spanIdxShape = new long[]{1, numSpans, 2};
            long[] spanMaskShape = new long[]{1, numSpans};

            boolean[][] spanMaskArr = new boolean[1][numSpans];

// 2. Fill the inner array with true values
            Arrays.fill(spanMaskArr[0], true);

            // Manage all allocations safely inside the resource block
            try (OnnxTensor inputIdsTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(inputIds), batchShape);
                 OnnxTensor attentionMaskTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(attentionMask), batchShape);
                 OnnxTensor textLengthsTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(textLengthsArr), lengthShape);
                 OnnxTensor wordsMaskTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(wordsMaskArr), batchShape);
                 OnnxTensor spanIdxTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(spanIdxArr), spanIdxShape);
                 OnnxTensor spanMaskTensor = OnnxTensor.createTensor(env, spanMaskArr)) {

                Map<String, OnnxTensor> inputs = new HashMap<>();
                inputs.put("input_ids", inputIdsTensor);
                inputs.put("attention_mask", attentionMaskTensor);
                inputs.put("text_lengths", textLengthsTensor);
                inputs.put("words_mask", wordsMaskTensor);
                inputs.put("span_idx", spanIdxTensor);    // Added span_idx
                inputs.put("span_mask", spanMaskTensor);  // Added span_mask

                try (OrtSession.Result results = session.run(inputs)) {
                    // NOTE: Depending on your specific model, logits output dimension layout shifts
                    // from standard token arrays to multi-dimensional matrices like float[][][] or float[][][][]
                    // matching your span length dimensions.
                    float[][][] logits = (float[][][]) results.get(0).getValue();
                    return postProcess(logits, encoding, text, labels, 0.4f);
                }
            }
        } catch (OrtException e) {
            throw new RuntimeException("Inference failed", e);
        }
    }

    private static List<Entity> postProcess(float[][][] logits, Encoding encoding, String originalText, List<String> labels, float threshold) {
        List<Entity> entities = new ArrayList<>();

        int seqLen = logits[0].length;
        int numClasses = logits[0][0].length;

        // In DJL 0.36.0, this retrieves the exact bounding spans for the tokens
        CharSpan[] charSpans = encoding.getCharTokenSpans();

        for (int i = 0; i < seqLen; i++) {
            // Skip tokens that don't map to characters (like padding or some special tokens)
            if (charSpans[i] == null) {
                continue;
            }

            int maxClassIdx = -1;
            float maxScore = -Float.MAX_VALUE;

            for (int j = 0; j < numClasses; j++) {
                float score = sigmoid(logits[0][i][j]);
                if (score > maxScore) {
                    maxScore = score;
                    maxClassIdx = j;
                }
            }

            if (maxClassIdx > 0 && maxClassIdx <= labels.size() && maxScore >= threshold) {
                String targetLabel = labels.get(maxClassIdx - 1);

                // Extract values using the CharSpan API getters
                int charStart = charSpans[i].getStart();
                int charEnd = charSpans[i].getEnd();

                if (charStart < originalText.length() && charEnd <= originalText.length() && charStart < charEnd) {
                    String entityText = originalText.substring(charStart, charEnd);
                    entities.add(new Entity(entityText, targetLabel, charStart, charEnd, maxScore));
                }
            }
        }

        return mergeSpans(entities);
    }

    private static float sigmoid(float x) {
        return (float) (1.0 / (1.0 + Math.exp(-x)));
    }

    private static List<Entity> mergeSpans(List<Entity> tokens) {
        if (tokens.isEmpty()) return tokens;

        List<Entity> merged = new ArrayList<>();
        Entity current = tokens.get(0);

        for (int i = 1; i < tokens.size(); i++) {
            Entity next = tokens.get(i);
            if (next.start <= current.end + 1 && next.label.equals(current.label)) {
                current.end = next.end;
                current.text += " " + next.text;
                current.score = Math.max(current.score, next.score);
            } else {
                merged.add(current);
                current = next;
            }
        }
        merged.add(current);
        return merged;
    }

    // Properly clean up resources when Spring shuts down the application context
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
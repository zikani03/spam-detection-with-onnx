package me.zikani.labs.ml.glinner;

import org.apache.commons.compress.utils.Sets;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.util.HashSet;
import java.util.List;
import java.util.Objects;
import java.util.Set;
import java.util.stream.Collectors;

import static me.zikani.labs.ml.glinner.GlinnerService.DEFAULT_SUPPORTED_LABELS;
import static org.springframework.http.ResponseEntity.ok;

@RequestMapping("/api/v1/ner")
@RestController
public class GlinnerController {

    private final GlinnerEntityExtractionService extractionService;

    public GlinnerController(@Autowired GlinnerEntityExtractionService extractionService) {
        this.extractionService = extractionService;
    }

    @PostMapping
    public ResponseEntity<GlinnerResponse> extractEntities(@RequestBody Request request) throws Exception {
        return ok(extractionService.extractEntities(request, Objects.requireNonNullElse(request.entityTypes(), new HashSet<>(DEFAULT_SUPPORTED_LABELS))));
    }

    @GetMapping("/supported-labels")
    public ResponseEntity<List<String>> getSupportedLabels() {
        return ok(DEFAULT_SUPPORTED_LABELS);
    }
}

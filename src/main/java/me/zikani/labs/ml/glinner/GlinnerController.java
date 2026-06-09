package me.zikani.labs.ml.glinner;

import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

import static org.springframework.http.ResponseEntity.ok;

@RequestMapping("/api/v1/ner")
@RestController
public class GlinnerController {

    private final GlinnerEntityExtractionService extractionService;

    public GlinnerController(@Autowired GlinnerEntityExtractionService extractionService) {
        this.extractionService = extractionService;
    }

    @PostMapping
    public ResponseEntity<GlinnerResponse> checkSpam(@RequestBody Request request) throws Exception {
        return ok(extractionService.extractEntities(request, new String[] {
            "company",
            "person",
            "product",
            "location"
        }));
    }
}

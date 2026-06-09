package me.zikani.labs.ml.summarizer;

import me.zikani.labs.ml.spamdetector9000.SpamCheckRequest;
import me.zikani.labs.ml.spamdetector9000.SpamCheckResponse;
import me.zikani.labs.ml.spamdetector9000.SpamDetectionService;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

import java.io.FileInputStream;
import java.io.InputStream;

import static org.springframework.http.ResponseEntity.ok;

@RequestMapping("/api/document/summarize")
@RestController
public class DocumentSummarizerController {
    private final SummarizerService summarizerService;

    public DocumentSummarizerController(@Autowired SummarizerService summarizerService) {
        this.summarizerService = summarizerService;
    }

    @PostMapping
    public ResponseEntity<String> checkSpam(@RequestBody InputStream request) throws Exception {
        return ok(summarizerService.summarize(request));
    }
}

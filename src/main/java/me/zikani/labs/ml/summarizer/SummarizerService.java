package me.zikani.labs.ml.summarizer;

import me.zikani.labs.ml.spamdetector9000.SpamCheckRequest;

import java.io.InputStream;

public interface SummarizerService {
    String summarize(InputStream request);
}

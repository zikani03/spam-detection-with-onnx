package me.zikani.labs.ml.summarizer;

import org.springframework.stereotype.Service;

import java.io.InputStream;

@Service
public class SummarizerServiceImpl implements SummarizerService {
    @Override
    public String summarize(InputStream request) {
        return "";
    }
}

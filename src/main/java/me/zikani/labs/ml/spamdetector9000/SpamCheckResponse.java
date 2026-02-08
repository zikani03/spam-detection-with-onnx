package me.zikani.labs.ml.spamdetector9000;

public record SpamCheckResponse(String result, double confidence, String id, long checkDurationMillis) {
}

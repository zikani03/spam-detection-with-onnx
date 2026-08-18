package me.zikani.labs.ml.glinner;

import java.util.Set;

public record Request (String content, String requestId, String token, Set<String> entityTypes){}
package me.zikani.labs.ml.glinner;

import java.util.Set;

public interface GlinnerEntityExtractionService {
    GlinnerResponse extractEntities(Request request, Set<String> entityTypes);
}

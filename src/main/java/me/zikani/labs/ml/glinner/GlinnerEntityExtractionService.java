package me.zikani.labs.ml.glinner;

public interface GlinnerEntityExtractionService {
    GlinnerResponse extractEntities(Request request, String[] strings);
}

// Included from the pinned ggml-base C++ translation unit.
extern "C" q4_profile * q4_prof(void) {
    static const bool enabled = getenv("Q4_PROFILE") != nullptr;
    static thread_local q4_profile local{};
    return enabled ? &local : nullptr;
}
extern "C" q4_handoff * q4_next(void) {
    static thread_local q4_handoff local{};
    return &local;
}
extern "C" q4_chain * q4_extension(void) {
    static thread_local q4_chain local{};
    return &local;
}
extern "C" q4_chain * q4_continuation(void) {
    static thread_local q4_chain first{};
    // All Metal encoding for a continuation runs on this graph's thread.
    auto * second=q4_extension();
    return second->recording ? second : &first;
}

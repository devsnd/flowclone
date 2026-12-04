// Keep stdout for the protocol; Whisper diagnostics go to stderr.
// Request: decimal sample count, newline, then native-endian float32 PCM.
// Reply: decimal UTF-8 byte count, newline, then transcript bytes.
#include "whisper.h"

#include <cstdio>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

int main(int argc, char ** argv) {
    if (argc != 4) {
        std::cerr << "Usage: flowclone-whisper-stream MODEL LANGUAGE PROMPT\n";
        return 1;
    }
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    std::cin.tie(nullptr);
    auto params = whisper_context_default_params();
    std::unique_ptr<whisper_context, decltype(&whisper_free)> ctx(
        whisper_init_from_file_with_params(argv[1], params), whisper_free);
    if (!ctx) {
        return 2;
    }
    auto decode = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    decode.language = argv[2];
    decode.initial_prompt = argv[3][0] ? argv[3] : nullptr;
    decode.no_context = true;
    decode.no_timestamps = true;
    decode.print_realtime = false;
    decode.print_progress = false;
    decode.print_timestamps = false;
    decode.print_special = false;

    std::string header;
    while (std::getline(std::cin, header)) {
        if (header.empty() || header.size() > 6 || header.find_first_not_of("0123456789") != std::string::npos) {
            return 3;
        }
        const auto count = std::stoi(header);
        if (count <= 0 || count > 5 * WHISPER_SAMPLE_RATE) {
            return 3;
        }
        std::vector<float> pcm(count);
        if (!std::cin.read(reinterpret_cast<char *>(pcm.data()), count * sizeof(float))) {
            return 3;
        }
        if (whisper_full(ctx.get(), decode, pcm.data(), count) != 0) {
            return 4;
        }
        std::string text;
        const int segments = whisper_full_n_segments(ctx.get());
        for (int i = 0; i < segments; ++i) {
            text += whisper_full_get_segment_text(ctx.get(), i);
        }
        std::cout << text.size() << '\n' << text << std::flush;
        if (!std::cout) {
            return 5;
        }
    }
}
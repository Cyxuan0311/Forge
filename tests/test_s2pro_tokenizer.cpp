// Manual tool: encode text with the S2 Pro tokenizer.json and print ids.
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "forge/tts/s2pro/s2pro_tokenizer.h"

int main(int argc, char** argv) {
    std::string tok_path = argc > 1 ? argv[1] : "/mnt/f/s2golden/tokenizer.json";
    std::string text = argc > 2 ? argv[2] : "Hello, this is a test.";
    forge::tts::s2pro::S2ProTokenizer tok;
    std::string err;
    if (!tok.load(tok_path, &err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    auto ids = tok.encode(text);
    std::printf("ids[%zu]:", ids.size());
    for (int id : ids)
        std::printf(" %d", id);
    std::printf("\n");
    std::fprintf(stderr, "im_start=%d im_end=%d voice=%d\n", tok.config().im_start_id,
                 tok.config().im_end_id, tok.config().voice_id);
    return 0;
}

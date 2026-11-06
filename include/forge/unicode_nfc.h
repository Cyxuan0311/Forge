#pragma once

// Unicode NFC (Canonical Decomposition + Canonical Composition, UAX #15)
// normalization, used by tokenizers whose GGUF pre-tokenizer declares an NFC
// normalizer (tokenizer.ggml.pre == "raon"). The tables are the Unicode
// canonical decomposition/composition maps (from llama.cpp, MIT).

#include <string>

namespace forge {

// Normalize a UTF-8 string to NFC. Invalid UTF-8 sequences are passed through
// unchanged (callers are expected to hand us well-formed UTF-8).
std::string nfc_normalize(const std::string& utf8);

}  // namespace forge

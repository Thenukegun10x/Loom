#include "loom/tokenizer.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace loom;

namespace {

std::vector<int32_t> parse_csv(const std::string& s) {
    std::vector<int32_t> out;
    size_t pos = 0;
    while (pos < s.size()) {
        size_t comma = s.find(',', pos);
        std::string tok = s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (!tok.empty()) out.push_back(static_cast<int32_t>(std::strtol(tok.c_str(), nullptr, 10)));
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out;
}

void print_ids(const std::vector<int32_t>& ids) {
    for (size_t i = 0; i < ids.size(); ++i) {
        std::printf("%s%d", i == 0 ? "" : ",", ids[i]);
    }
    std::printf("\n");
}

} // namespace

int main(int argc, char** argv) {
    std::string tok_path;
    std::string mode = "encode";
    std::string input;
    bool stdin_mode = false;
    bool add_special = true;
    bool skip_special = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--tokenizer" && i + 1 < argc) tok_path = argv[++i];
        else if (a == "encode" || a == "decode") mode = a;
        else if (a == "--text" && i + 1 < argc) input = argv[++i];
        else if (a == "--ids" && i + 1 < argc) input = argv[++i];
        else if (a == "--no-special") add_special = false;
        else if (a == "--skip-special") skip_special = true;
        else if (a == "-") stdin_mode = true;
        else if (a == "--help" || a == "-h") {
            std::fprintf(stderr,
                         "usage: loom_tokenize --tokenizer <tokenizer.json> encode [--no-special] (--text <utf8> | -)\n"
                         "       loom_tokenize --tokenizer <tokenizer.json> decode [--skip-special] (--ids <csv> | -)\n");
            return 0;
        } else {
            input = a;
        }
    }
    if (tok_path.empty()) {
        std::fprintf(stderr, "loom_tokenize: missing --tokenizer <path>\n");
        return 1;
    }

    Tokenizer tokenizer;
    if (Status st = Tokenizer::load_file(tok_path, tokenizer); !st) {
        std::fprintf(stderr, "loom_tokenize: %s\n", st.message.c_str());
        return 1;
    }

    if (stdin_mode) {
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (mode == "encode") {
                std::vector<int32_t> ids;
                if (Status st = tokenizer.encode(line, ids, add_special); !st) {
                    std::fprintf(stderr, "loom_tokenize: %s\n", st.message.c_str());
                    return 1;
                }
                print_ids(ids);
            } else {
                std::string text;
                if (Status st = tokenizer.decode(parse_csv(line), text, skip_special); !st) {
                    std::fprintf(stderr, "loom_tokenize: %s\n", st.message.c_str());
                    return 1;
                }
                // Escape newlines so one input line maps to one output line.
                for (const char ch : text) {
                    if (ch == '\n') std::fputs("\\n", stdout);
                    else if (ch == '\r') std::fputs("\\r", stdout);
                    else std::putchar(ch);
                }
                std::putchar('\n');
            }
        }
        return 0;
    }

    if (mode == "encode") {
        std::vector<int32_t> ids;
        if (Status st = tokenizer.encode(input, ids, add_special); !st) {
            std::fprintf(stderr, "loom_tokenize: %s\n", st.message.c_str());
            return 1;
        }
        print_ids(ids);
    } else {
        std::string text;
        if (Status st = tokenizer.decode(parse_csv(input), text, skip_special); !st) {
            std::fprintf(stderr, "loom_tokenize: %s\n", st.message.c_str());
            return 1;
        }
        std::fwrite(text.data(), 1, text.size(), stdout);
    }
    return 0;
}

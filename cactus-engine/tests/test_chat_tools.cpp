#include "test_utils.h"
#include "../src/chat_tools.h"

#include <string>
#include <vector>

using namespace TestUtils;
using chat_tools::extract_lfm2_tool_calls;
using chat_tools::py_literal_to_json;

namespace {

bool unescapes_single_quote_in_single_quoted_string() {
    size_t pos = 0;
    return py_literal_to_json(R"('it\'s raining')", pos) == R"("it's raining")";
}

bool unescapes_single_quote_in_double_quoted_string() {
    size_t pos = 0;
    return py_literal_to_json(R"("it\'s raining")", pos) == R"("it's raining")";
}

bool preserves_escaped_backslash_before_single_quote() {
    size_t pos = 0;
    return py_literal_to_json(R"('trailing\\')", pos) == R"("trailing\\")";
}

bool preserves_escaped_backslash_followed_by_escaped_single_quote() {
    size_t pos = 0;
    return py_literal_to_json(R"('a\\\'b')", pos) == R"("a\\'b")";
}

bool escapes_raw_double_quote_inside_single_quoted_string() {
    size_t pos = 0;
    return py_literal_to_json(R"('say "hi"')", pos) == R"("say \"hi\"")";
}

bool preserves_standard_json_escapes() {
    size_t pos = 0;
    return py_literal_to_json(R"('line1\nline2\t\"q\"')", pos) == R"("line1\nline2\t\"q\"")";
}

bool extracts_lfm2_tool_call_with_escaped_single_quote() {
    std::string text = R"(<|tool_call_start|>[send_note(body='don\'t forget "milk"', tags=['o\'clock'])]<|tool_call_end|>)";
    std::vector<std::string> calls;
    extract_lfm2_tool_calls(text, calls);
    return calls.size() == 1
        && calls[0] == R"({"name": "send_note", "arguments": {"body": "don't forget \"milk\"", "tags": ["o'clock"]}})"
        && text.empty();
}

}

int main() {
    TestRunner runner("Chat Tools Parsing");
    runner.run_test("Unescape single quote in single-quoted literal", unescapes_single_quote_in_single_quoted_string());
    runner.run_test("Unescape single quote in double-quoted literal", unescapes_single_quote_in_double_quoted_string());
    runner.run_test("Preserve escaped backslash at string end", preserves_escaped_backslash_before_single_quote());
    runner.run_test("Preserve escaped backslash before escaped single quote", preserves_escaped_backslash_followed_by_escaped_single_quote());
    runner.run_test("Escape raw double quote inside single quotes", escapes_raw_double_quote_inside_single_quoted_string());
    runner.run_test("Preserve standard JSON escapes", preserves_standard_json_escapes());
    runner.run_test("Extract LFM2 tool call with escaped single quote", extracts_lfm2_tool_call_with_escaped_single_quote());
    runner.print_summary();
    return runner.all_passed() ? 0 : 1;
}

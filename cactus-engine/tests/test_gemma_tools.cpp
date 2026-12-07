#include <iostream>
#include <string>
#include "../src/gemma_tools.h"

static int failures = 0;

static void check_eq(const std::string& name, const std::string& got, const std::string& want) {
    if (got == want) {
        std::cout << "PASS " << name << "\n";
    } else {
        std::cerr << "FAIL " << name << "\n  got:  " << got << "\n  want: " << want << "\n";
        failures++;
    }
}

static void check_contains(const std::string& name, const std::string& got, const std::string& needle) {
    if (got.find(needle) != std::string::npos) {
        std::cout << "PASS " << name << "\n";
    } else {
        std::cerr << "FAIL " << name << "\n  got:    " << got << "\n  needle: " << needle << "\n";
        failures++;
    }
}

int main() {
    {
        std::string params = R"({"type":"object","properties":{"description":{"type":"string","description":"Event details"},"type":{"type":"string","description":"Event category"},"title":{"type":"string","description":"Event title"}},"required":["title","description","type"]})";
        std::string out = gemma::format_function_declaration("create_event", "Create event", params);
        check_contains("keeps_description_param", out, "description:{description:<|\"|>Event details<|\"|>,type:<|\"|>STRING<|\"|>}");
        check_contains("keeps_type_param", out, "type:{description:<|\"|>Event category<|\"|>,type:<|\"|>STRING<|\"|>}");
    }

    {
        std::string params = R"({"type":"object","properties":{"filter":{"type":"object","properties":{"properties":{"type":"string"},"required":{"type":"boolean"},"nullable":{"type":"boolean"}}}}})";
        std::string out = gemma::format_function_declaration("search", "Search", params);
        check_contains("keeps_nested_schema_named_params", out,
                       "filter:{properties:{nullable:{type:<|\"|>BOOLEAN<|\"|>},properties:{type:<|\"|>STRING<|\"|>},required:{type:<|\"|>BOOLEAN<|\"|>}},type:<|\"|>OBJECT<|\"|>}");
    }

    {
        std::string params = R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})";
        std::string out = gemma::format_function_declaration("weather", "Get weather", params);
        check_eq("omitted_param_description_no_leading_comma", out,
                 "declaration:weather{description:<|\"|>Get weather<|\"|>,parameters:{properties:{city:{type:<|\"|>STRING<|\"|>}},required:[<|\"|>city<|\"|>],type:<|\"|>OBJECT<|\"|>}}");
    }

    {
        std::string params = R"({"type":"object"})";
        std::string out = gemma::format_function_declaration("ping", "Ping service", params);
        check_eq("omitted_properties_no_leading_comma", out,
                 "declaration:ping{description:<|\"|>Ping service<|\"|>,parameters:{type:<|\"|>OBJECT<|\"|>}}");
    }

    {
        std::string params = R"({"type":"object","properties":{"unit":{"type":"string","description":"Temp unit","enum":["c","f"]}},"required":["unit"]})";
        std::string out = gemma::format_function_declaration("set_unit", "Set unit", params);
        check_eq("preserves_description_and_enum_formatting", out,
                 "declaration:set_unit{description:<|\"|>Set unit<|\"|>,parameters:{properties:{unit:{description:<|\"|>Temp unit<|\"|>,enum:[<|\"|>c<|\"|>,<|\"|>f<|\"|>],type:<|\"|>STRING<|\"|>}},required:[<|\"|>unit<|\"|>],type:<|\"|>OBJECT<|\"|>}}");
    }

    {
        std::string params = R"({"type":"object","properties":{"a":{"type":"string"}},"required":[123]})";
        std::string out = gemma::format_function_declaration("bad_req_token", "Bad req", params);
        check_contains("malformed_required_non_quote_terminates", out, "declaration:bad_req_token{");
    }

    {
        std::string params = R"({"type":"object","properties":{"items":{"type":"array","items":{"type":"object","properties":{"type":{"type":"string"}},"required":["type"   ]}}},"required":["items"   })";
        std::string out = gemma::format_function_declaration("bad_req_unclosed", "Unclosed req", params);
        check_contains("malformed_required_unclosed_terminates_and_keeps_type", out, "type:{type:<|\"|>STRING<|\"|>}");
    }

    if (failures > 0) {
        std::cerr << failures << " test(s) failed\n";
        return 1;
    }
    std::cout << "ALL 8 CHECKS PASSED\n";
    return 0;
}

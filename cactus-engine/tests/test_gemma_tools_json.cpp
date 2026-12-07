#include <iostream>
#include <string>
#include "picojson.h"
#include "../src/gemma_tools.h"

static int failures = 0;

static void check_json_eq(const std::string& name, const std::string& got, const std::string& want) {
    picojson::value parsed;
    std::string err = picojson::parse(parsed, got);
    if (!err.empty()) {
        std::cerr << "FAIL " << name << " (invalid JSON: " << err << ")\n  got: " << got << "\n";
        failures++;
        return;
    }
    if (got == want) {
        std::cout << "PASS " << name << "\n";
    } else {
        std::cerr << "FAIL " << name << "\n  got:  " << got << "\n  want: " << want << "\n";
        failures++;
    }
}

int main() {
    check_json_eq("valid_numbers_preserved",
                  gemma::args_to_json("{a:0,b:-0,c:42,d:-3.14,e:1.5e-3,f:true,g:false,h:null}"),
                  R"({"a":0,"b":-0,"c":42,"d":-3.14,"e":1.5e-3,"f":true,"g":false,"h":null})");

    check_json_eq("quotes_nan_inf_hex_phone_zip",
                  gemma::args_to_json("{name:Nan,lim:Infinity,hex:0x10,phone:+14155551234,zip:02138,dot:.5,trail:5.}"),
                  R"({"name":"Nan","lim":"Infinity","hex":"0x10","phone":"+14155551234","zip":"02138","dot":".5","trail":"5."})");

    check_json_eq("to_json_value_quotes_non_rfc_numbers",
                  "[" + gemma::to_json_value("NaN") + "," + gemma::to_json_value("-inf") + "," +
                  gemma::to_json_value("+123") + "," + gemma::to_json_value("007") + "," +
                  gemma::to_json_value("-42.5e+2") + "]",
                  R"(["NaN","-inf","+123","007",-42.5e+2])");

    check_json_eq("truncated_array_preserves_last_element",
                  gemma::args_to_json("{items:[1, 2"),
                  R"({"items":[1,2]})");

    check_json_eq("single_bracket_truncated_array_safe",
                  gemma::args_to_json("{items:["),
                  R"({"items":[]})");

    check_json_eq("nested_truncated_array_safe",
                  gemma::args_to_json("{items:[[1, 2"),
                  R"({"items":[[1,2]]})");

    if (failures > 0) {
        std::cerr << failures << " test(s) failed\n";
        return 1;
    }
    std::cout << "ALL 6 CHECKS PASSED\n";
    return 0;
}

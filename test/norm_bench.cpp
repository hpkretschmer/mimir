#include <chrono>

#include <format>
#include <map>
#include <print>
#include <sstream>

#include <doctest/doctest.h>

#include <mim/driver.h>

#include <mim/ast/parser.h>

#include <mim/plug/buffer/autogen_norm.h>
#include <mim/plug/clos/autogen_norm.h>
#include <mim/plug/demo/autogen_norm.h>
#include <mim/plug/mem/autogen_norm.h>
#include <mim/plug/option/autogen_norm.h>
#include <mim/plug/refly/autogen_norm.h>

using namespace mim;

namespace {

// The hand-written normalizers on master that the `norm` rules replaced.
namespace hand {

const Def* type(const Def*, const Def*, const Def* arg) { return arg->type(); }

const Def* check_bot(const Def*, const Def*, const Def* arg) { return arg->isa<Bot>() ? arg : nullptr; }

const Def* check(const Def* type, const Def*, const Def* arg) {
    auto [cond, val, msg] = arg->projs<3>();
    return cond == type->world().lit_tt() ? val : nullptr;
}

const Def* load(const Def* type, const Def*, const Def* arg) {
    auto& w         = type->world();
    auto [mem, ptr] = arg->projs<2>();
    if (ptr->isa<Bot>()) return w.tuple({mem, w.bot(type->proj(2, 1))});
    return nullptr;
}

const Def* store(const Def*, const Def*, const Def* arg) {
    auto [mem, ptr, val] = arg->projs<3>();
    if (ptr->isa<Bot>() || val->isa<Bot>()) return mem;
    return nullptr;
}

const Def* unwrap_unsafe(const Def*, const Def*, const Def* arg) {
    if (auto name = arg->isa<Name>()) arg = name->op();
    if (auto inj = arg->isa<Inj>(); inj && inj->index() == 1) return inj->value();
    return nullptr;
}

const Def* bottom(const Def*, const Def*, const Def* arg) { return arg; }

const Def* const_idx(const Def* type, const Def*, const Def* arg) {
    auto& w = type->world();
    if (auto n = Lit::isa(arg); n && *n > 42) return w.lit(w.type_idx(arg), 42);
    return nullptr;
}

const Def* shape(const Def* type, const Def* callee, const Def* arg) {
    auto index     = arg->proj(2, 1);
    auto [r, s, T] = callee->as<App>()->args<3>();
    return type->world().extract(s, index);
}

} // namespace hand

struct Fns {
    NormalizeFn hand, match, check, hybrid;
};

/// Times the four normalizers in @p fns on the application in the body of each `extern lam` in @p terms.
void bench(std::string_view plugin, std::string_view terms, const std::map<std::string, Fns>& fns) {
    Driver driver;
    auto& w = driver.world();
    w.set("normbench");
    auto ast    = ast::AST(w);
    auto parser = ast::Parser(ast);
    // Like the differential test: without the library, the terms stay unnormalized.
    auto source = std::istringstream(std::format("import {};\n{}", plugin, terms));
    auto file   = parser.import(source, "normbench.mim");
    REQUIRE(file);
    file->bind(ast);
    ast.error().ack();
    file->compile(ast);
    driver.load(plugin);
    for (auto [flags, entry] : ast.flags2annex())
        if (!fe::lookup(w.annexes().flags2entry(), flags)) w.annexes().attach(flags, entry.sym, entry.def);

    constexpr int N = 100'000;
    for (auto mut : w.externals().muts()) {
        auto lam = mut->isa<Lam>();
        if (!lam) continue;
        auto name = std::string(lam->sym().view());
        auto app  = lam->body()->as<App>();
        auto i    = fns.find(name);
        REQUIRE(i != fns.end());

        auto line = std::format("{:>8} {:<18}", plugin, name);
        auto res  = std::array<const Def*, 4>();
        size_t k  = 0;
        for (auto fn : {i->second.hand, i->second.match, i->second.check, i->second.hybrid}) {
            auto gid   = w.curr_gid();
            auto start = std::chrono::steady_clock::now();
            for (int j = 0; j != N; ++j)
                res[k] = fn(app->type(), app->callee(), app->arg());
            auto ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count() / N;
            line += std::format(" {:8.1f} ns {:5.1f} defs", ns, double(w.curr_gid() - gid) / N);
            ++k;
        }
        std::println("{}", line);
        // The rules are no exact copy of the hand-written normalizers, e.g. `check` only folds `tt`.
        CHECK(res[1] == res[2]);
        CHECK(res[2] == res[3]);
    }
}

} // namespace

TEST_CASE("norm: benchmark the hand-written, structural, and Check-based normalizers" * doctest::skip()) {
    std::println("{:>8} {:<18} {:>20} {:>20} {:>20} {:>20}", "plugin", "term", "hand-written", "structural", "Check",
                 "hybrid");
    bench("refly", R"(
        extern lam yes_type (x: Nat): * = refly.type x;
        extern lam yes_check (x: Nat): Nat = refly.check (tt, x, "msg");
        extern lam no_check (b: Bool, x: Nat): Nat = refly.check (b, x, "msg");
        extern lam yes_bot (): Nat = refly.check_bot ⊥:Nat;
        extern lam no_bot (x: Nat): Nat = refly.check_bot x;
    )",
          {
              {"yes_type",
               {hand::type, plug::refly::normalize_type_match, plug::refly::normalize_type_check,
                plug::refly::normalize_type}},
              {"yes_check",
               {hand::check, plug::refly::normalize_check_rules_match, plug::refly::normalize_check_rules_check,
                plug::refly::normalize_check_rules}},
              {"no_check",
               {hand::check, plug::refly::normalize_check_rules_match, plug::refly::normalize_check_rules_check,
                plug::refly::normalize_check_rules}},
              {"yes_bot",
               {hand::check_bot, plug::refly::normalize_check_bot_rules_match,
                plug::refly::normalize_check_bot_rules_check, plug::refly::normalize_check_bot_rules}},
              {"no_bot",
               {hand::check_bot, plug::refly::normalize_check_bot_rules_match,
                plug::refly::normalize_check_bot_rules_check, plug::refly::normalize_check_bot_rules}},
          });
    bench("mem", R"(
        extern lam yes_load (m: mem.M 0): [mem.M 0, Nat] = mem.load (m, ⊥:(mem.Ptr0 Nat));
        extern lam no_load (m: mem.M 0, p: mem.Ptr0 Nat): [mem.M 0, Nat] = mem.load (m, p);
        extern lam yes_store (m: mem.M 0, p: mem.Ptr0 Nat): mem.M 0 = mem.store (m, p, ⊥:Nat);
        extern lam no_store (m: mem.M 0, p: mem.Ptr0 Nat, v: Nat): mem.M 0 = mem.store (m, p, v);
    )",
          {
              {"yes_load",
               {hand::load, plug::mem::normalize_load_rules_match, plug::mem::normalize_load_rules_check,
                plug::mem::normalize_load_rules}},
              {"no_load",
               {hand::load, plug::mem::normalize_load_rules_match, plug::mem::normalize_load_rules_check,
                plug::mem::normalize_load_rules}},
              {"yes_store",
               {hand::store, plug::mem::normalize_store_rules_match, plug::mem::normalize_store_rules_check,
                plug::mem::normalize_store_rules}},
              {"no_store",
               {hand::store, plug::mem::normalize_store_rules_match, plug::mem::normalize_store_rules_check,
                plug::mem::normalize_store_rules}},
          });
    bench("option", R"(
        extern lam yes_some (x: Nat): Nat = option.unwrap_unsafe (option.Opt#Some x);
        extern lam no_var (o: option.Opt@Nat): Nat = option.unwrap_unsafe o;
    )",
          {
              {"yes_some",
               {hand::unwrap_unsafe, plug::option::normalize_unwrap_unsafe_match,
                plug::option::normalize_unwrap_unsafe_check, plug::option::normalize_unwrap_unsafe}},
              {"no_var",
               {hand::unwrap_unsafe, plug::option::normalize_unwrap_unsafe_match,
                plug::option::normalize_unwrap_unsafe_check, plug::option::normalize_unwrap_unsafe}},
          });
    bench("clos", R"(
        extern lam yes_bottom (x: Nat): Nat = clos.anno.bottom x;
    )",
          {
              {"yes_bottom",
               {hand::bottom, plug::clos::normalize_clos_match<plug::clos::anno::bottom>,
                plug::clos::normalize_clos_check<plug::clos::anno::bottom>,
                plug::clos::normalize_clos<plug::clos::anno::bottom>}},
          });
    bench("demo", R"(
        extern lam yes_big (): Idx 100 = demo.const_idx 100;
        extern lam no_small (): Idx 10 = demo.const_idx 10;
    )",
          {
              {"yes_big",
               {hand::const_idx, plug::demo::normalize_const_match, plug::demo::normalize_const_check,
                plug::demo::normalize_const}},
              {"no_small",
               {hand::const_idx, plug::demo::normalize_const_match, plug::demo::normalize_const_check,
                plug::demo::normalize_const}},
          });
    bench("buffer", R"(
        extern lam yes_lit (b: buffer.Buf (2, (3, 5), I32), i: Idx 2): Nat = buffer.shape (2, (3, 5), I32) (b, i);
        extern lam yes_var (rsT: [r: Nat, s: «r; Nat», T: *], b: buffer.Buf rsT, i: Idx rsT#0₃): Nat =
            buffer.shape rsT (b, i);
    )",
          {
              {"yes_lit",
               {hand::shape, plug::buffer::normalize_shape_match, plug::buffer::normalize_shape_check,
                plug::buffer::normalize_shape}},
              {"yes_var",
               {hand::shape, plug::buffer::normalize_shape_match, plug::buffer::normalize_shape_check,
                plug::buffer::normalize_shape}},
          });
}

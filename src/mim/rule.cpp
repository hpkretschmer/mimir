#include "mim/rule.h"

#include "mim/check.h"
#include "mim/world.h"

namespace mim {

namespace {

/// A Hole for each meta variable of type @p type, whose later types mention the Hole%s of the earlier ones.
const Def* holes(World& w, const Def* type, fe::Vector<Hole*>& all) {
    if (auto n = Lit::isa(type->arity()); n && *n > 1 && (type->isa<Sigma>() || type->isa<Arr>())) {
        auto ops = DefVec();
        for (size_t i = 0, e = size_t(*n); i != e; ++i)
            ops.emplace_back(holes(w, w.component(type, ops, e, i), all));
        return w.tuple(type, ops);
    }
    return all.emplace_back(w.mut_hole(type));
}

} // namespace

const Def* Rule::fire(const Def* arg) const {
    if (isa_mut() && !is_set()) return nullptr;
    auto& w  = world();
    auto var = has_var();
    if (!var) return lhs() == arg && guard() == w.lit_tt() ? rhs() : nullptr;

    // Fresh Hole%s per match, since Check::match resolves them for good.
    // TODO each attempt leaves the instance of the lhs behind until Cleanup
    // TODO `«n; P»` against an Arr also matches with `n := 1`, which Check never tries, as it does not backtrack
    auto all = fe::Vector<Hole*>();
    auto ops = reduce(holes(w, meta(), all));
    if (!Check::match(ops[0], arg, all) || !std::ranges::all_of(all, [](Hole* hole) { return hole->is_set(); }))
        return nullptr;
    return ops[1]->zonk() == w.lit_tt() ? ops[2]->zonk() : nullptr;
}

} // namespace mim

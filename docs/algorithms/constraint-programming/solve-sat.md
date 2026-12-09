# solve_sat

Boolean satisfiability ([SAT](https://en.wikipedia.org/wiki/Boolean_satisfiability_problem)). Feed it clauses in CNF (conjunctive normal form), get back a satisfying assignment. This is the engine under the hood of constraint programming and many other solvers.

## When to Use

- Boolean constraint satisfaction
- Configuration validity checking
- Dependencies, exclusions, implications
- When your problem is naturally boolean

## Signature

```python
def solve_sat(
    clauses: Sequence[Sequence[int]],
    *,
    assumptions: Sequence[int] | None = None,
    max_conflicts: int = 100_000,
    max_restarts: int = 10_000,
    solution_limit: int = 1,
    luby_factor: int = 100,
) -> Result[dict[int, bool]]
```

## Parameters

| Parameter | Description |
|-----------|-------------|
| `clauses` | List of clauses in CNF. Each clause is a list of literals. Positive = variable, negative = NOT variable. |
| `assumptions` | Force certain literals to be true/false before solving |
| `max_conflicts` | Maximum conflicts before giving up |
| `solution_limit` | Find up to this many solutions (use `result.solutions`) |

## Example

```python
from solvor import solve_sat

# (x1 OR x2) AND (NOT x1 OR x3) AND (NOT x2 OR NOT x3)
# CNF: [[1, 2], [-1, 3], [-2, -3]]
result = solve_sat([[1, 2], [-1, 3], [-2, -3]])
print(result.solution)  # {1: True, 2: False, 3: True} or similar
```

## Unit Propagation Only

`unit_propagate(clauses)` stops where `solve_sat` makes its first guess: it applies unit clauses until nothing changes and returns only the forced variables. Use it when the question is "what follows without guessing", as in puzzles whose rules only allow direct deductions.

```python
from solvor import unit_propagate

result = unit_propagate([[1], [-1, 2], [2, 3]])
print(result.solution)  # {1: True, 2: True}; x3 stays open
```

The status is `INFEASIBLE` when propagation alone falsifies a clause, else `OPTIMAL`.

## Incremental Solving

Some rules are too big to write down up front, so you solve, look at the answer, add a clause that rules out what went wrong, and solve again. `SatSolver` keeps what it learned between those calls, so each round builds on the last one instead of starting over.

```python
from solvor import SatSolver

solver = SatSolver([[1, 2], [-1, 2]])
result = solver.solve()                   # OPTIMAL, x2 is True

solver.add_clause([-2, 3])
solver.solve(assumptions=[-3])            # INFEASIBLE, but only under this assumption
solver.solve()                            # OPTIMAL again: assumptions last one call
```

Clauses can be added but not removed; to try something temporarily, pass it as an assumption. `solve` returns one solution; for enumeration, add a clause that blocks each solution you get back, or use `solve_sat(..., solution_limit=n)`.

## Cardinality Constraints

"Exactly two of these four are true" comes up a lot, and writing it out as clauses by hand is tedious. `at_most_k`, `at_least_k` and `exactly_k` return the clauses for you:

```python
from solvor import exactly_k, solve_sat

north, east, south, west = 1, 2, 3, 4
clauses = exactly_k([north, east, south, west], 2) + [[north], [-east]]
result = solve_sat(clauses)               # north and one of south/west
```

They use no helper variables, so they add one clause per group of k+1 (or n-k+1) literals. That's tiny for small groups like a grid cell's neighbours, and still fine for exactly-one over a few hundred options, but at-most-10-of-50 would be C(50, 11), over 37 billion clauses.

## CNF Format

- Each clause is a disjunction (OR)
- Clauses are conjuncted (AND)
- Positive integer = variable is true
- Negative integer = variable is false

```python
# x1 AND (x2 OR x3) AND (NOT x1 OR NOT x2)
clauses = [[1], [2, 3], [-1, -2]]
```

## How It Works

**The brute force disaster:** With n variables, there are 2ⁿ possible assignments. Trying them all is hopeless for n > 30 or so.

**DPLL foundation:** The classic algorithm uses two key ideas:

1. **Unit propagation:** If a clause has only one unassigned literal, that literal must be true. This triggers a cascade—setting one variable often forces others.

2. **Pure literal elimination:** If a variable appears only positive (or only negative) across all clauses, set it to satisfy those clauses for free.

**CDCL improvement:** Modern SAT solvers add conflict-driven clause learning:

1. When you hit a conflict (a clause becomes false), analyze *why*
2. Learn a new clause that prevents this conflict pattern
3. Backjump directly to the decision that caused the conflict

**The algorithm:**

1. **Propagate:** Apply unit propagation until fixpoint
2. **Conflict?** If a clause is falsified:
   - Analyze conflict to learn a new clause
   - Backjump to the decision level that caused it
3. **Decide:** Pick an unassigned variable, guess a value
4. **Repeat** until all variables assigned (SAT) or no decisions left (UNSAT)

**Watched literals:** Instead of checking every clause after each assignment, each clause "watches" two literals. Only when a watched literal becomes false do we check if propagation is needed. This makes propagation nearly O(1) per assignment.

**Restarts:** Periodically restart the search but keep learned clauses. This escapes bad decision orderings. Luby sequence controls restart frequency.

**Why it works:** Learned clauses prune the search tree exponentially. A conflict that took 1000 decisions to find gets encoded in a clause, so you never repeat that mistake. Good variable ordering (VSIDS heuristic) focuses on "active" variables involved in recent conflicts.

## Complexity

- **Time:** NP-complete (the canonical NP-complete problem)
- **Guarantees:** Finds a solution or proves none exists

## Tips

1. **Variable numbering.** Variables must be positive integers. Use 1, 2, 3... not 0, 1, 2.
2. **Unit propagation.** The solver handles this automatically. Single-literal clauses force assignments.
3. **For complex constraints.** Use the `Model` class instead of encoding everything to CNF manually.

## See Also

- [Model (CP)](cp.md) - Higher-level constraint programming
- [solve_exact_cover](solve-exact-cover.md) - For exact cover problems

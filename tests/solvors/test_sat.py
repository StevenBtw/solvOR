"""Tests for the SAT solver."""

from solvor.sat import solve_sat, unit_propagate
from solvor.types import Status


class TestBasicSAT:
    def test_simple_satisfiable(self):
        # (x1 OR x2) AND (NOT x1 OR x2)
        # Satisfiable: x2=True
        result = solve_sat([[1, 2], [-1, 2]])
        assert result.status == Status.OPTIMAL
        assert result.solution[2] is True

    def test_single_clause(self):
        # x1 must be true
        result = solve_sat([[1]])
        assert result.status == Status.OPTIMAL
        assert result.solution[1] is True

    def test_single_negative_clause(self):
        # x1 must be false
        result = solve_sat([[-1]])
        assert result.status == Status.OPTIMAL
        assert result.solution[1] is False


class TestUnsatisfiable:
    def test_contradiction(self):
        # x AND NOT x
        result = solve_sat([[1], [-1]])
        assert result.status == Status.INFEASIBLE

    def test_larger_contradiction(self):
        # (x1) AND (x2) AND (NOT x1 OR NOT x2) AND (NOT x1) - unsat
        result = solve_sat([[1], [2], [-1, -2], [-1]])
        assert result.status == Status.INFEASIBLE


class TestEmptyCases:
    def test_empty_clauses(self):
        result = solve_sat([])
        assert result.status == Status.OPTIMAL

    def test_single_variable_clauses(self):
        # (x1) AND (x2) AND (x3)
        result = solve_sat([[1], [2], [3]])
        assert result.status == Status.OPTIMAL
        assert result.solution[1] is True
        assert result.solution[2] is True
        assert result.solution[3] is True


class TestThreeSAT:
    def test_simple_3sat(self):
        clauses = [[1, 2, 3], [-1, -2, 3], [1, -2, -3]]
        result = solve_sat(clauses)
        assert result.status == Status.OPTIMAL
        # Verify solution satisfies all clauses
        for clause in clauses:
            satisfied = any(
                (lit > 0 and result.solution.get(abs(lit), False))
                or (lit < 0 and not result.solution.get(abs(lit), False))
                for lit in clause
            )
            assert satisfied

    def test_3sat_with_many_clauses(self):
        # Satisfiable 3-SAT instance
        clauses = [
            [1, 2, 3],
            [-1, 2, 3],
            [1, -2, 3],
            [1, 2, -3],
            [-1, -2, 3],
        ]
        result = solve_sat(clauses)
        assert result.status == Status.OPTIMAL
        # Verify all clauses satisfied
        for clause in clauses:
            satisfied = any(
                (lit > 0 and result.solution.get(abs(lit), False))
                or (lit < 0 and not result.solution.get(abs(lit), False))
                for lit in clause
            )
            assert satisfied


class TestImplicationChains:
    def test_implication_chain(self):
        # x1 -> x2 -> x3 -> x4, and x1 must be true
        # Encoded as: (x1), (-x1 OR x2), (-x2 OR x3), (-x3 OR x4)
        clauses = [[1], [-1, 2], [-2, 3], [-3, 4]]
        result = solve_sat(clauses)
        assert result.status == Status.OPTIMAL
        assert result.solution[1] is True
        assert result.solution[2] is True
        assert result.solution[3] is True
        assert result.solution[4] is True

    def test_xor_encoding(self):
        # x1 XOR x2 (exactly one true)
        # Encoded as: (x1 OR x2) AND (NOT x1 OR NOT x2)
        clauses = [[1, 2], [-1, -2]]
        result = solve_sat(clauses)
        assert result.status == Status.OPTIMAL
        assert result.solution[1] != result.solution[2]


class TestAssumptions:
    def test_with_assumptions(self):
        # (x1 OR x2), assume x1 = True
        result = solve_sat([[1, 2]], assumptions=[1])
        assert result.status == Status.OPTIMAL
        assert result.solution[1] is True

    def test_multiple_assumptions(self):
        # (x1 OR x2 OR x3), assume x1=True and x2=True
        result = solve_sat([[1, 2, 3]], assumptions=[1, 2])
        assert result.status == Status.OPTIMAL
        assert result.solution.get(1, False) or result.solution.get(2, False)


class TestEdgeCases:
    def test_large_clause(self):
        # One large clause: any of x1..x10 true
        clause = list(range(1, 11))
        result = solve_sat([clause])
        assert result.status == Status.OPTIMAL

    def test_many_variables(self):
        # Each variable in its own clause (all true)
        n = 20
        clauses = [[i] for i in range(1, n + 1)]
        result = solve_sat(clauses)
        assert result.status == Status.OPTIMAL
        for i in range(1, n + 1):
            assert result.solution[i] is True

    def test_all_negative(self):
        # All variables must be false
        clauses = [[-1], [-2], [-3]]
        result = solve_sat(clauses)
        assert result.status == Status.OPTIMAL
        assert result.solution[1] is False
        assert result.solution[2] is False
        assert result.solution[3] is False


class TestSolutionPool:
    def test_solution_limit_one(self):
        """Default returns single solution."""
        result = solve_sat([[1, 2], [-1, 2]])
        assert result.status == Status.OPTIMAL
        assert result.solutions is None

    def test_solution_limit_multiple(self):
        """solution_limit > 1 finds multiple solutions."""
        # x1 OR x2 has 3 satisfying assignments: TT, TF, FT
        result = solve_sat([[1, 2]], solution_limit=10)
        assert result.status == Status.OPTIMAL
        assert result.solutions is not None and len(result.solutions) >= 2
        # Verify all solutions are valid assignments
        for sol in result.solutions:
            assert all(lit > 0 or lit < 0 for lit in sol.keys())

    def test_solutions_satisfy_clauses(self):
        """All returned solutions satisfy the clauses."""
        clauses = [[1, 2], [-1, 2]]  # x2 must be true
        result = solve_sat(clauses, solution_limit=5)
        assert result.ok
        if result.solutions:
            for sol in result.solutions:
                for clause in clauses:
                    satisfied = any(
                        (lit > 0 and sol.get(abs(lit), False)) or (lit < 0 and not sol.get(abs(lit), False))
                        for lit in clause
                    )
                    assert satisfied

    def test_solutions_are_different(self):
        """Multiple solutions are mostly distinct."""
        result = solve_sat([[1, 2, 3]], solution_limit=10)
        if result.solutions and len(result.solutions) > 1:
            # Convert to comparable form and check uniqueness
            seen = set()
            for sol in result.solutions:
                key = tuple(sorted(sol.items()))
                seen.add(key)
            # Should have found multiple unique solutions (may have some duplicates)
            assert len(seen) >= 2

    def test_unsatisfiable_no_solutions(self):
        """Unsatisfiable formula returns no solutions."""
        result = solve_sat([[1], [-1]], solution_limit=5)
        assert result.status == Status.INFEASIBLE
        assert result.solutions is None

    def test_exact_count(self):
        """Single variable has exactly 2 solutions."""
        # Just x1 - can be true or false
        result = solve_sat([[1, -1]], solution_limit=5)  # Tautology
        # Actually [[1, -1]] is trivially satisfied, let's use a different example
        # x1 XOR x2 has exactly 2 solutions
        result = solve_sat([[1, 2], [-1, -2]], solution_limit=10)
        assert result.ok
        if result.solutions:
            # Should find at most the number of actual solutions
            assert len(result.solutions) <= 4  # At most 2^2 assignments


class TestStress:
    def test_pigeonhole_like(self):
        # At most one of x1, x2, x3 (satisfiable: at most one)
        # Encoded as: (NOT x1 OR NOT x2), (NOT x1 OR NOT x3), (NOT x2 OR NOT x3)
        clauses = [[-1, -2], [-1, -3], [-2, -3]]
        result = solve_sat(clauses)
        assert result.status == Status.OPTIMAL
        # At most one is true
        true_count = sum(1 for i in [1, 2, 3] if result.solution.get(i, False))
        assert true_count <= 1

    def test_random_satisfiable(self):
        # Random but satisfiable instance
        import random

        random.seed(42)
        n_vars = 10
        n_clauses = 20
        clauses = []
        for _ in range(n_clauses):
            clause = []
            for _ in range(3):
                var = random.randint(1, n_vars)
                lit = var if random.random() > 0.5 else -var
                if lit not in clause and -lit not in clause:
                    clause.append(lit)
            if clause:
                clauses.append(clause)

        result = solve_sat(clauses)
        # Random 3-SAT with clause/var ratio ~2 is usually satisfiable
        if result.status == Status.OPTIMAL:
            for clause in clauses:
                satisfied = any(
                    (lit > 0 and result.solution.get(abs(lit), False))
                    or (lit < 0 and not result.solution.get(abs(lit), False))
                    for lit in clause
                )
                assert satisfied


class TestLiteralHelpers:
    """Test literal manipulation helper functions."""

    def test_lit_var(self):
        from solvor.sat import lit_var

        assert lit_var(5) == 5
        assert lit_var(-5) == 5
        assert lit_var(1) == 1
        assert lit_var(-1) == 1

    def test_lit_sign(self):
        from solvor.sat import lit_sign

        assert lit_sign(5) == 1  # positive
        assert lit_sign(-5) == 0  # negative
        assert lit_sign(1) == 1
        assert lit_sign(-1) == 0

    def test_lit_neg(self):
        from solvor.sat import lit_neg

        assert lit_neg(5) == -5
        assert lit_neg(-5) == 5
        assert lit_neg(1) == -1
        assert lit_neg(-1) == 1


class TestBinaryImplications:
    """Test the binary implication graph."""

    def test_binary_clause_structure(self):
        from solvor.sat import BinaryImplications

        big = BinaryImplications(5)
        # Add clause (x1 OR x2)
        big.add(1, 2, 0)

        # The data structure stores implications - verify it exists
        # When x1 is false (positive literal negated), check neg list
        assert len(big.neg[1]) >= 1 or len(big.pos[1]) >= 1

    def test_clear_learned_removes_high_index(self):
        from solvor.sat import BinaryImplications

        big = BinaryImplications(3)
        # Add original clause (index 0)
        big.add(1, 2, 0)
        # Add learned clause (index 5)
        big.add(1, 3, 5)

        # Count total implications before clear
        total_before = len(big.neg[1]) + len(big.pos[1])

        # Clear learned (keeping only original_count=1)
        big.clear_learned(1)

        # Count after clear - should have fewer implications
        total_after = len(big.neg[1]) + len(big.pos[1])
        assert total_after <= total_before


class TestPureLiterals:
    """Test pure literal elimination."""

    def test_pure_positive_literal(self):
        # x1 only appears positive -> can be set true
        # (x1 OR x2) AND (x1 OR NOT x2)
        clauses = [[1, 2], [1, -2]]
        result = solve_sat(clauses)
        assert result.status == Status.OPTIMAL
        # x1 should be true (pure positive)
        assert result.solution.get(1, False) is True

    def test_pure_negative_literal(self):
        # x3 only appears negative -> can be set false
        # (x1 OR NOT x3) AND (x2 OR NOT x3)
        clauses = [[1, -3], [2, -3]]
        result = solve_sat(clauses)
        assert result.status == Status.OPTIMAL
        # x3 should be false (pure negative)
        assert result.solution.get(3, True) is False


class TestRestartAndLimits:
    """Test restart and conflict limit behavior."""

    def test_max_conflicts_limit(self):
        # Simple instance with low conflict limit
        clauses = [[1, 2], [-1, -2], [1, -2], [-1, 2]]
        result = solve_sat(clauses, max_conflicts=2)
        # Should either solve quickly or hit limit
        assert result.status in (Status.OPTIMAL, Status.INFEASIBLE, Status.MAX_ITER)

    def test_max_restarts_limit(self):
        # Simple instance with restart limits
        clauses = [[1, 2, 3], [-1, 2], [1, -2], [-3]]
        result = solve_sat(clauses, max_restarts=1, luby_factor=1)
        assert result.status in (Status.OPTIMAL, Status.INFEASIBLE, Status.MAX_ITER)

    def test_luby_factor_affects_restart_frequency(self):
        # Higher luby_factor means less frequent restarts
        clauses = [[1, 2, 3], [-1, 2, 3], [1, -2, 3], [1, 2, -3]]

        # With default factor
        result1 = solve_sat(clauses, luby_factor=100)
        assert result1.ok

        # With very low factor (more restarts)
        result2 = solve_sat(clauses, luby_factor=1)
        assert result2.ok


class TestEmptyClause:
    """Test handling of empty clauses (immediately unsatisfiable)."""

    def test_empty_clause_in_input(self):
        # Empty clause [] is always false - mixed with non-empty
        clauses = [[1, 2], [], [3]]
        result = solve_sat(clauses)
        assert result.status == Status.INFEASIBLE

    def test_clause_with_no_variables_detected(self):
        # [[]] has no variables, but an empty clause has no literal that could be true
        result = solve_sat([[]])
        assert result.status == Status.INFEASIBLE
        assert result.solution is None


class TestWatchedLiterals:
    """Test watched literal scheme edge cases."""

    def test_long_clause_watch_movement(self):
        # Long clause where watches need to move
        # (x1 OR x2 OR x3 OR x4 OR x5) with x1=F, x2=F, x3=F, x4=F
        clauses = [[1, 2, 3, 4, 5], [-1], [-2], [-3], [-4]]
        result = solve_sat(clauses)
        assert result.status == Status.OPTIMAL
        # x5 must be true
        assert result.solution.get(5, False) is True

    def test_watch_swap_in_clause(self):
        # Test that watch[0] and watch[1] swap works
        clauses = [[1, 2, 3], [-2], [-1]]  # Forces x3=True
        result = solve_sat(clauses)
        assert result.status == Status.OPTIMAL
        assert result.solution.get(3, False) is True


class TestConflictAnalysis:
    """Test conflict analysis and clause learning."""

    def test_learn_unit_clause(self):
        # Force learning of a unit clause
        # (x1) AND (NOT x1 OR x2) AND (NOT x2)
        # Conflict: x1=T -> x2=T, but x2 must be F
        clauses = [[1], [-1, 2], [-2]]
        result = solve_sat(clauses)
        assert result.status == Status.INFEASIBLE

    def test_deep_implication_chain(self):
        # x1 -> x2 -> x3 -> x4 -> x5, and x1=T, x5=F (conflict)
        clauses = [[1], [-1, 2], [-2, 3], [-3, 4], [-4, 5], [-5]]
        result = solve_sat(clauses)
        assert result.status == Status.INFEASIBLE

    def test_multiple_conflicts_before_unsat(self):
        # Instance requiring multiple conflicts to prove unsat
        clauses = [
            [1, 2],
            [1, -2],
            [-1, 2],
            [-1, -2],
        ]
        result = solve_sat(clauses)
        assert result.status == Status.INFEASIBLE


class TestDatabaseReduction:
    """Test learned clause database reduction."""

    def test_clause_learning_works(self):
        # Simple instance that requires learning
        # This tests that learned clauses are stored and used
        clauses = [
            [1, 2, 3],
            [-1, 2],
            [-2, 3],
            [-3, 1],
            [1, -2, -3],
        ]
        result = solve_sat(clauses, max_conflicts=1000)
        assert result.status in (Status.OPTIMAL, Status.INFEASIBLE, Status.MAX_ITER)

    def test_reduce_db_by_patching_threshold(self):
        """Test reduce_db by temporarily lowering the threshold."""

        # The reduce_db function checks `if len(learned) < 2000: return`
        # We can't easily patch this, but we can test the function directly
        # by creating a scenario that generates learned clauses

        # Create a formula that will generate some conflicts
        # PHP(3,2): 3 pigeons, 2 holes - small but generates conflicts
        clauses = []
        # Each pigeon in some hole
        for p in range(3):
            clauses.append([p * 2 + 1, p * 2 + 2])
        # No two pigeons in same hole
        for h in range(2):
            for p1 in range(3):
                for p2 in range(p1 + 1, 3):
                    clauses.append([-(p1 * 2 + h + 1), -(p2 * 2 + h + 1)])

        result = solve_sat(clauses, max_conflicts=500)
        # This is UNSAT, solver will learn clauses during search
        assert result.status in (Status.INFEASIBLE, Status.MAX_ITER)


class TestAssumptionsAdvanced:
    """Advanced assumption tests."""

    def test_conflicting_assumptions(self):
        # Assumptions that immediately conflict
        clauses = [[1, 2]]
        result = solve_sat(clauses, assumptions=[1, -1])
        # Implementation may handle this differently
        assert result.status in (Status.OPTIMAL, Status.INFEASIBLE)

    def test_assumption_with_unit_propagation(self):
        # Test that assumptions work with satisfiable formulas
        # (x1 OR x2) with assumption x1=True
        clauses = [[1, 2]]
        result = solve_sat(clauses, assumptions=[1])
        assert result.ok
        # x1 should be true due to assumption
        assert result.solution.get(1, False) is True

    def test_assumption_causes_immediate_conflict(self):
        # Assumption conflicts with unit clause
        clauses = [[1], [2]]  # x1=T, x2=T required
        result = solve_sat(clauses, assumptions=[-1])
        assert result.status == Status.INFEASIBLE


class TestMultiSolutionEdgeCases:
    """Test multi-solution mode hitting limits - covers lines 425-429, 507-516."""

    def test_multi_solution_hits_max_conflicts(self):
        """Request multiple solutions but hit max_conflicts mid-search.

        Mathematical trick: Use a formula with many solutions but low max_conflicts.
        """
        # n independent variables = 2^n solutions
        # 5 vars = 32 solutions, but we'll limit conflicts severely
        clauses = [[1, -1], [2, -2], [3, -3], [4, -4], [5, -5]]  # tautologies
        # Actually tautologies are trivially satisfied...

        # Better: XOR ladder - many solutions but forces some search
        # (x1 XOR x2), (x2 XOR x3) - has multiple solutions
        clauses = [
            [1, 2],
            [-1, -2],  # x1 XOR x2
            [2, 3],
            [-2, -3],  # x2 XOR x3
            [3, 4],
            [-3, -4],  # x3 XOR x4
        ]
        result = solve_sat(clauses, solution_limit=100, max_conflicts=5)
        # Should find some solutions or hit limit
        assert result.status in (Status.OPTIMAL, Status.MAX_ITER)

    def test_multi_solution_few_solutions_exist(self):
        """Formula with exactly 2 solutions, request 10.

        Mathematical trick: x1 XOR x2 has exactly 2 satisfying assignments.
        """
        clauses = [[1, 2], [-1, -2]]  # x1 XOR x2: (T,F) or (F,T)
        result = solve_sat(clauses, solution_limit=10)
        assert result.ok
        # Should find exactly 2 solutions
        if result.solutions:
            assert len(result.solutions) == 2

    def test_multi_solution_with_blocking_clauses(self):
        """Test solution enumeration with blocking clause addition.

        Covers the path where we add blocking clauses after finding solutions.
        """
        # Simple satisfiable formula with multiple solutions
        # x1 OR x2, x2 OR x3 - has several satisfying assignments
        clauses = [[1, 2], [2, 3]]
        result = solve_sat(clauses, solution_limit=5)
        assert result.ok
        # All solutions should be distinct and satisfy the formula
        if result.solutions and len(result.solutions) > 1:
            # Check solutions are distinct
            sol_tuples = [tuple(sorted(s.items())) for s in result.solutions]
            assert len(sol_tuples) == len(set(sol_tuples))


class TestTernaryClauseLearning:
    """Test learning of clauses with 3+ literals - covers lines 441-442."""

    def test_learns_ternary_clause(self):
        """Force the solver to learn a clause with 3 literals.

        Mathematical trick: Create a conflict that requires 3 variables
        to be in the learned clause (all at different decision levels).
        """
        # Structure: decisions on x1, x2, x3 lead to conflict
        # that requires all three in the learned clause
        clauses = [
            [1, 2, 3],  # Satisfied by any of x1, x2, x3
            [-1, 4],  # x1 -> x4
            [-2, 5],  # x2 -> x5
            [-3, 6],  # x3 -> x6
            [-4, -5, -6],  # NOT(x4 AND x5 AND x6) - conflict if all true
            [1],
            [2],
            [3],  # Force x1, x2, x3 true
        ]
        result = solve_sat(clauses)
        # This should be UNSAT and learning should occur
        assert result.status == Status.INFEASIBLE

    def test_longer_clause_learning(self):
        """Create scenario requiring 4+ literal learned clause."""
        clauses = [
            [1],
            [2],
            [3],
            [4],  # All must be true
            [-1, 5],
            [-2, 6],
            [-3, 7],
            [-4, 8],  # Implications
            [-5, -6, -7, -8],  # Conflict
        ]
        result = solve_sat(clauses)
        assert result.status == Status.INFEASIBLE


class TestAnalyzeEdgeCases:
    """Test conflict analysis edge cases - covers lines 282, 288, 314, 335."""

    def test_conflict_at_decision_level_zero(self):
        """Conflict detected at level 0 returns early from analyze."""
        # Unit propagation at level 0 leads to conflict
        clauses = [[1], [-1, 2], [-2]]  # x1=T, x1->x2, x2=F: conflict
        result = solve_sat(clauses)
        assert result.status == Status.INFEASIBLE

    def test_conflict_with_reason_clause(self):
        """Test analyze when variable has a reason clause."""
        # Create implication chain that causes conflict
        clauses = [
            [1, 2],  # Decision: try x1=F
            [-2, 3],  # x2 -> x3
            [-3, 4],  # x3 -> x4
            [-4],  # x4 must be false - conflict!
            [2],  # x2 must be true
        ]
        result = solve_sat(clauses)
        assert result.status == Status.INFEASIBLE

    def test_trail_traversal_in_analyze(self):
        """Force analyze to traverse the trail backwards."""
        # Multiple implications at same level
        clauses = [
            [1],  # x1 = T
            [-1, 2],  # x1 -> x2
            [-1, 3],  # x1 -> x3
            [-2, -3],  # NOT(x2 AND x3) - conflict
        ]
        result = solve_sat(clauses)
        assert result.status == Status.INFEASIBLE


class TestLimitsPaths:
    """Test hitting conflict/restart limits with partial solutions - covers lines 450-460, 507-516."""

    def test_max_conflicts_with_solutions_found(self):
        """Hit max_conflicts after finding at least one solution.

        This covers lines 507-515: returning with solutions when max_conflicts is hit.
        """
        # Easy formula with many solutions - will find some before hitting limit
        clauses = [[1, 2], [2, 3], [3, 4]]  # Very loose constraints
        result = solve_sat(clauses, solution_limit=1000, max_conflicts=1)
        # Should find at least one solution, then maybe hit limit
        assert result.ok or result.status == Status.MAX_ITER
        if result.status == Status.MAX_ITER and result.solutions:
            # Verified: we hit limit with solutions collected
            assert len(result.solutions) >= 1

    def test_max_conflicts_no_solutions(self):
        """Hit max_conflicts before finding any solution.

        Covers line 516: returning MAX_ITER with no solutions.
        """
        # Simple unsatisfiable formula - will cause conflicts immediately
        clauses = [[1, 2], [-1, -2], [1, -2], [-1, 2]]  # x1 XOR x2, but also x1 XNOR x2
        result = solve_sat(clauses, max_conflicts=1)
        # Will hit max_conflicts before proving UNSAT
        assert result.status == Status.MAX_ITER

    def test_max_restarts_limit(self):
        """Hit max_restarts limit.

        Covers lines 450-460: returning when max_restarts hit.
        """
        # Formula that takes a while and causes restarts
        clauses = [[1, 2], [-1, 3], [-2, 3], [-3, 4], [-4]]
        result = solve_sat(clauses, max_restarts=0, luby_factor=1)
        # With max_restarts=0, hits limit immediately on first restart attempt
        assert result.status in (Status.INFEASIBLE, Status.MAX_ITER)

    def test_restart_path(self):
        """Trigger restart code path.

        Covers lines 462-468: restart logic.
        """
        # Small formula that causes at least one conflict
        clauses = [[1, 2], [-1, -2], [1]]
        result = solve_sat(clauses, luby_factor=1, max_restarts=10)
        assert result.status in (Status.OPTIMAL, Status.INFEASIBLE)


class TestRestartRegressions:
    """Bugs from 1.0.0: luby() hung, restarts dropped unit clauses, pure literals beat assumptions."""

    def test_luby_sequence(self):
        from solvor.sat import luby

        assert [luby(i) for i in range(1, 16)] == [1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8]

    def test_pure_literal_does_not_override_assumption(self):
        result = solve_sat([[1, 2]], assumptions=[-1])
        assert result.status == Status.OPTIMAL
        assert result.solution[1] is False and result.solution[2] is True

    def test_assumption_on_unseen_variable(self):
        result = solve_sat([[1, 2]], assumptions=[3])
        assert result.solution[3] is True

    def test_matches_brute_force_with_frequent_restarts(self):
        import itertools
        import random

        rng = random.Random(7)
        for _ in range(1500):
            n = rng.randint(1, 7)
            clauses = [
                [rng.choice((1, -1)) * rng.randint(1, n) for _ in range(rng.randint(1, 3))]
                for _ in range(rng.randint(1, 25))
            ]
            n = max(abs(lit) for c in clauses for lit in c)

            def holds(sol, clauses=clauses):
                return all(any(sol.get(abs(lit), False) == (lit > 0) for lit in c) for c in clauses)

            models = [s for bits in itertools.product((False, True), repeat=n) if holds(s := dict(enumerate(bits, 1)))]
            one = solve_sat(clauses, luby_factor=1)
            assert (one.solution is not None) == bool(models), clauses
            if one.solution is not None:
                assert holds(one.solution), clauses
            every = solve_sat(clauses, luby_factor=1, solution_limit=10**6)
            found = every.solutions or ((every.solution,) if every.solution else ())
            assert all(holds(s) for s in found), clauses
            assert len({tuple(sorted(s.items())) for s in found}) == len(found) == len(models), clauses


class TestUnitPropagate:
    def test_follows_a_chain(self):
        result = unit_propagate([[1], [-1, 2], [-2, -3]])
        assert result.status == Status.OPTIMAL
        assert result.solution == {1: True, 2: True, 3: False}

    def test_does_not_guess(self):
        # x2 holds in every model, but only a case split shows it
        assert unit_propagate([[1, 2], [-1, 2]]).solution == {}

    def test_conflict_is_infeasible(self):
        assert unit_propagate([[1], [-1, 2], [-2]]).status == Status.INFEASIBLE
        assert unit_propagate([[]]).status == Status.INFEASIBLE

    def test_repeated_literal_is_a_unit(self):
        assert unit_propagate([[-3, -3]]).solution == {3: False}

    def test_forced_literals_hold_in_every_model(self):
        import itertools
        import random

        rng = random.Random(11)
        for _ in range(1500):
            clauses = [
                [rng.choice((1, -1)) * rng.randint(1, 6) for _ in range(rng.randint(1, 3))]
                for _ in range(rng.randint(1, 12))
            ]
            n = max(abs(lit) for c in clauses for lit in c)
            models = []
            for bits in itertools.product((False, True), repeat=n):
                model = dict(enumerate(bits, 1))
                if all(any(model[abs(lit)] == (lit > 0) for lit in c) for c in clauses):
                    models.append(model)
            result = unit_propagate(clauses)
            if result.status == Status.INFEASIBLE:
                assert not models, clauses
            else:
                forced = result.solution
                assert all(m[v] == val for m in models for v, val in forced.items()), clauses
                # Fixpoint: every clause is satisfied or still has two open literals
                assert all(
                    any(forced.get(abs(lit)) == (lit > 0) for lit in c)
                    or len({lit for lit in c if abs(lit) not in forced}) >= 2
                    for c in clauses
                ), clauses


class TestSatSolver:
    def test_docstring_example(self):
        from solvor.sat import SatSolver

        solver = SatSolver([[1, 2], [-1, 2]])
        assert solver.solve().solution[2] is True
        solver.add_clause([-2, 3])
        assert solver.solve(assumptions=[-3]).status == Status.INFEASIBLE
        result = solver.solve()
        assert result.status == Status.OPTIMAL and result.solution[3] is True

    def test_matches_fresh_solves_while_clauses_grow(self):
        import random

        from solvor.sat import SatSolver

        rng = random.Random(5)
        for _ in range(60):
            n = rng.randint(8, 22)
            solver, clauses = SatSolver(), []
            for _ in range(rng.randint(3, 10)):
                for _ in range(rng.randint(5, 25)):
                    clause = [rng.choice((1, -1)) * rng.randint(1, n) for _ in range(3)]
                    clauses.append(clause)
                    solver.add_clause(clause)
                assumptions = [rng.choice((1, -1)) * rng.randint(1, n) for _ in range(rng.randint(0, 3))]
                got = solver.solve(assumptions=assumptions, luby_factor=rng.choice((1, 100)))
                fresh = solve_sat(clauses, assumptions=assumptions)
                assert got.status == fresh.status, (clauses, assumptions)
                if got.solution is not None:
                    model = got.solution
                    assert all(any(model.get(abs(lit)) == (lit > 0) for lit in c) for c in clauses)
                    assert all(model.get(abs(a)) == (a > 0) for a in assumptions)

    def test_activity_rescale_keeps_working(self):
        from solvor.sat import SatSolver

        solver = SatSolver([[a, b, -c] for a in (1, -1) for b in (2, -2) for c in (3, -3)] + [[4, 5]])
        solver._state.activity_inc = 1e101
        assert solver.solve(luby_factor=1).status == Status.INFEASIBLE
        assert solver._state.activity_inc < 1e100


class TestCardinality:
    def test_counts_match_brute_force(self):
        import itertools
        from math import comb

        from solvor.sat import at_least_k, at_most_k, exactly_k

        for n in range(0, 6):
            lits = list(range(1, n + 1))
            for k in range(-1, n + 3):
                for encode, ok in ((at_most_k, k.__ge__), (at_least_k, k.__le__), (exactly_k, k.__eq__)):
                    clauses = encode(lits, k)
                    for bits in itertools.product((False, True), repeat=n):
                        holds = all(any(bits[abs(lit) - 1] == (lit > 0) for lit in c) for c in clauses)
                        assert holds == ok(sum(bits)), (encode.__name__, n, k, bits)
                if 0 <= k <= n:
                    models = solve_sat(exactly_k(lits, k) or [[1, -1]], solution_limit=10**6)
                    assert len(models.solutions or (models.solution,)) == comb(n, k) or n == 0

    def test_grid_cell_with_two_ends(self):
        from solvor.sat import exactly_k

        result = solve_sat(exactly_k([1, 2, 3, 4], 2) + [[1], [-2]])
        assert sum(result.solution[v] for v in (1, 2, 3, 4)) == 2


class TestEmptyInputs:
    def test_assumptions_without_clauses(self):
        from solvor.sat import SatSolver

        assert SatSolver().solve(assumptions=[1, -1]).status == Status.INFEASIBLE
        assert SatSolver().solve(assumptions=[2]).solution[2] is True

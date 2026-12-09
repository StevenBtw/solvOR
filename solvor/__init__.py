"""Solvor - Pure Python Optimization Solvers."""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version

# Register Rust adapters (must be after algorithm imports)
import solvor.rust.adapters  # noqa: F401
from solvor.a_star import astar, astar_grid
from solvor.anneal import anneal, exponential_cooling, linear_cooling, logarithmic_cooling
from solvor.articulation import articulation_points, bridges
from solvor.bayesian import bayesian_opt
from solvor.bellman_ford import bellman_ford
from solvor.bfgs import bfgs, lbfgs
from solvor.bfs import bfs, bfs_edges, dfs, dfs_edges
from solvor.bin_pack import solve_bin_pack
from solvor.bp import solve_bp
from solvor.cg import solve_cg
from solvor.community import louvain
from solvor.cp import Model
from solvor.differential_evolution import differential_evolution
from solvor.dijkstra import dijkstra, dijkstra_edges
from solvor.dlx import solve_exact_cover
from solvor.flow import max_flow, min_cost_flow, solve_assignment
from solvor.floyd_warshall import floyd_warshall
from solvor.genetic import evolve
from solvor.gradient import adam, gradient_descent, momentum, rmsprop
from solvor.hungarian import solve_hungarian
from solvor.interior_point import solve_lp_interior
from solvor.job_shop import solve_job_shop
from solvor.kcore import kcore, kcore_decomposition
from solvor.knapsack import solve_knapsack
from solvor.lns import alns, lns
from solvor.milp import MilpModel, solve_lexicographic, solve_milp
from solvor.mst import kruskal, prim
from solvor.nelder_mead import nelder_mead
from solvor.network_simplex import network_simplex
from solvor.pagerank import pagerank, pagerank_edges
from solvor.particle_swarm import particle_swarm
from solvor.powell import powell
from solvor.sat import SatSolver, at_least_k, at_most_k, exactly_k, solve_sat, unit_propagate
from solvor.scc import (
    condense,
    strongly_connected_components,
    strongly_connected_components_edges,
    topological_sort,
    topological_sort_edges,
)
from solvor.simplex import solve_lp
from solvor.tabu import solve_tsp, tabu_search
from solvor.types import Progress, ProgressCallback, Result, Status
from solvor.utils import FenwickTree, UnionFind
from solvor.vrp import Customer, Vehicle, VRPState, solve_vrptw

try:
    # Single source of truth: rust/Cargo.toml -> maturin -> installed metadata
    __version__ = _dist_version("solvor")
except PackageNotFoundError:  # imported from a source tree that was never installed
    __version__ = "0.0.0+unknown"
del PackageNotFoundError, _dist_version

__all__ = [
    "solve_lp",
    "solve_lp_interior",
    "solve_milp",
    "MilpModel",
    "solve_lexicographic",
    "tabu_search",
    "solve_tsp",
    "anneal",
    "exponential_cooling",
    "linear_cooling",
    "logarithmic_cooling",
    "solve_sat",
    "unit_propagate",
    "SatSolver",
    "at_most_k",
    "at_least_k",
    "exactly_k",
    "Model",
    "bayesian_opt",
    "evolve",
    "max_flow",
    "min_cost_flow",
    "solve_assignment",
    "gradient_descent",
    "momentum",
    "rmsprop",
    "adam",
    "bfgs",
    "lbfgs",
    "powell",
    "solve_exact_cover",
    "bfs",
    "bfs_edges",
    "dfs",
    "dfs_edges",
    "dijkstra",
    "dijkstra_edges",
    "astar",
    "astar_grid",
    "bellman_ford",
    "floyd_warshall",
    "strongly_connected_components",
    "strongly_connected_components_edges",
    "topological_sort",
    "topological_sort_edges",
    "condense",
    "pagerank",
    "pagerank_edges",
    "louvain",
    "articulation_points",
    "bridges",
    "kcore_decomposition",
    "kcore",
    "kruskal",
    "prim",
    "network_simplex",
    "solve_hungarian",
    "solve_job_shop",
    "solve_knapsack",
    "solve_bin_pack",
    "solve_bp",
    "solve_cg",
    "lns",
    "alns",
    "nelder_mead",
    "differential_evolution",
    "particle_swarm",
    "solve_vrptw",
    "Customer",
    "Vehicle",
    "VRPState",
    "FenwickTree",
    "UnionFind",
    "Status",
    "Result",
    "Progress",
    "ProgressCallback",
]

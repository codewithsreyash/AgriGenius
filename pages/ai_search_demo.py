"""
AgriGenius - AI Search Demonstration (A* Navigation - Unit 2 Syllabus)
======================================================================
Educational simulation demonstrating A* Heuristic Search for Agricultural Route Navigation:
- Node evaluation function: f(n) = g(n) + h(n)
  * g(n): Actual path cost from Farmer's Field to node n.
  * h(n): Admissible heuristic (Manhattan or Euclidean distance) to Agricultural Center (KVK).
  * f(n): Estimated lowest total route cost.
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from modules.ai_search import AStarGridSearch


def render_ai_search_demo():
    st.markdown("""
        <div style="background: linear-gradient(135deg, #14532d 0%, #166534 60%, #15803d 100%); padding: 22px 26px; border-radius: 12px; color: white; margin-bottom: 22px; box-shadow: 0 4px 12px rgba(20, 83, 45, 0.15);">
            <h2 class="banner-title" style="color: #ffffff !important; margin: 0; font-size: 24px; font-weight: 800;">🧭 AI Search Strategy: A* Algorithm (Unit 2 Syllabus)</h2>
            <p class="banner-sub" style="color: #dcfce7 !important; margin: 4px 0 0 0; font-size: 13.5px; font-weight: 500;">
                Educational Demonstration: Optimal Agricultural Logistics Navigation (Farmer's Field → Krishi Vigyan Kendra)
            </p>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    ### 📐 Theoretical Foundations of A* Search
    In Unit 2 of the AIML theory syllabus, **A* Search** is an informed best-first search algorithm combining:
    $$f(n) = g(n) + h(n)$$
    - **$g(n)$ (Path Cost):** The exact cost incurred to reach current node $n$ from the start state (Farmer's location).
    - **$h(n)$ (Heuristic Function):** The estimated cost from node $n$ to the goal state (Agricultural Assistance Center / KVK).
    - **Admissibility Condition:** $h(n) \\leq h^*(n)$ (the heuristic never overestimates the true remaining distance). 
      On a 4-directional grid, the **Manhattan Distance** ($|x_1 - x_2| + |y_1 - y_2|$) is provably admissible and consistent.
    """)

    st.markdown("---")

    col_ctrl, col_grid = st.columns([1, 1.4])

    with col_ctrl:
        st.subheader("⚙️ Navigation Parameters")
        grid_dim = 12
        search_engine = AStarGridSearch(rows=grid_dim, cols=grid_dim)

        st.markdown("**Start Node:** Farmer's Field `(0, 0)` [Top-Left]")
        st.markdown("**Goal Node:** Krishi Vigyan Kendra (KVK) `(11, 11)` [Bottom-Right]")

        heuristic_type = st.radio(
            "Select Heuristic Function h(n):",
            ["manhattan", "euclidean"],
            format_func=lambda h: "Manhattan Distance |x1-x2| + |y1-y2| (Recommended)" if h == "manhattan" else "Euclidean Distance sqrt(dx^2 + dy^2)"
        )

        scenario = st.selectbox(
            "Select Agricultural Terrain Scenario:",
            [
                "Scenario A: Minor irrigation canals (sparse obstacles)",
                "Scenario B: Flooded field barrier (maze obstacle)",
                "Scenario C: Open rural pasture (no obstacles)"
            ]
        )

        # Apply obstacle presets
        search_engine.clear_obstacles()
        if "Scenario A" in scenario:
            for r in [2, 3, 4]:
                search_engine.set_obstacle(r, 4)
            for c in [5, 6, 7]:
                search_engine.set_obstacle(7, c)
            search_engine.set_obstacle(8, 7)
            search_engine.set_obstacle(9, 7)
        elif "Scenario B" in scenario:
            # Wall with single opening
            for r in range(1, 10):
                if r != 5:  # gap at row 5
                    search_engine.set_obstacle(r, 6)
            for c in range(2, 9):
                search_engine.set_obstacle(9, c)

        run_search = st.button("🚀 Run A* Search", type="primary")

    with col_grid:
        st.subheader("🗺️ 12 × 12 Terrain Grid & Optimal Path")

        start_pos = (0, 0)
        goal_pos = (grid_dim - 1, grid_dim - 1)

        result = search_engine.search(start_pos, goal_pos, heuristic_metric=heuristic_type)

        fig, ax = plt.subplots(figsize=(7, 7))

        # Base grid
        display_map = np.zeros((grid_dim, grid_dim, 3))
        display_map[:, :] = [0.95, 0.95, 0.95]  # Open terrain

        # Draw obstacles (dark brown / flooded)
        for r in range(grid_dim):
            for c in range(grid_dim):
                if search_engine.grid[r, c] == 1:
                    display_map[r, c] = [0.4, 0.25, 0.15]

        # Draw explored nodes (light green)
        if result["success"]:
            for r, c in result["explored_order"]:
                if (r, c) != start_pos and (r, c) != goal_pos and search_engine.grid[r, c] == 0:
                    display_map[r, c] = [0.75, 0.90, 0.75]

            # Draw optimal path (bright green / emerald)
            for r, c in result["path"]:
                if (r, c) != start_pos and (r, c) != goal_pos:
                    display_map[r, c] = [0.15, 0.65, 0.25]

        # Start (Blue) and Goal (Red/Gold)
        display_map[start_pos[0], start_pos[1]] = [0.1, 0.4, 0.8]
        display_map[goal_pos[0], goal_pos[1]] = [0.85, 0.1, 0.1]

        ax.imshow(display_map)
        ax.set_xticks(range(grid_dim))
        ax.set_yticks(range(grid_dim))
        ax.grid(color="black", linestyle="-", linewidth=0.5)

        ax.text(start_pos[1], start_pos[0], "Farmer", color="white", fontsize=8, ha="center", va="center", fontweight="bold")
        ax.text(goal_pos[1], goal_pos[0], "KVK", color="white", fontsize=8, ha="center", va="center", fontweight="bold")

        ax.set_title(f"A* Search: Cost={result['cost']} steps | Explored={result['explored_count']} nodes")
        st.pyplot(fig)

    if result["success"]:
        st.success(f"""
        **Optimal Path Found:**
        - **Total Route Cost $g(Goal)$:** `{result['cost']:.0f}` steps.
        - **Explored Nodes:** `{result['explored_count']}` nodes evaluated out of 144 grid cells.
        - **Search Efficiency:** Evaluated only `{result['explored_count']/144*100:.1f}%` of the state space due to heuristic pruning!
        """)


if __name__ == "__main__":
    render_ai_search_demo()

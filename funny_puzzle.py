import heapq

def get_manhattan_distance(from_state, to_state=[1, 2, 3, 4, 5, 6, 7, 0, 0]):
    """
    INPUT: Two states (if second state is omitted then it is assumed that it is the goal state)
    RETURNS: A scalar that is the sum of Manhattan distances for all tiles.
    """
    distance = 0
    size = 3
    goal_positions = {}
    for i in range(len(to_state)):
        tile = to_state[i]
        if tile != 0:
            goal_positions[tile] = (i // size, i % size)  # (row, col)

    for i in range(len(from_state)):
        tile = from_state[i]
        if tile != 0:
            current_row, current_col = i // size, i % size
            goal_row, goal_col = goal_positions[tile]
            distance += abs(current_row - goal_row) + abs(current_col - goal_col)

    return distance
    
def get_count_heuristic(from_state, to_state=(1,2,3,4,5,6,7,0,0)):
    """
    INPUT: Two states (if second state is omitted then it is assumed that it is the goal state)

    RETURNS: A scalar that returns the count of the number of incorrectly placed elements in the from_state variable
    """
    num_incorrect_count = 0
    size = 3
    zero_goals = []  # Store valid positions for 0
    # dictionary to store the (row, col) of each tile for O(1) lookup
    goal_positions = {}
    for i in range(len(to_state)):
        tile = to_state[i]
        r, c = i // size, i % size
        if tile != 0:
            goal_positions[tile] = (r, c)
        else:
            zero_goals.append((r, c))

    for i in range(len(from_state)):
        tile = from_state[i]
        current_row, current_col = i // size, i % size
        if tile != 0:
            goal_row, goal_col = goal_positions[tile]
            if current_row != goal_row or current_col != goal_col:
                num_incorrect_count += 1
        else:
            is_in_valid_spot = False
            for z_r, z_c in zero_goals:
                if current_row == z_r and current_col == z_c:
                    is_in_valid_spot = True
                    break

            if not is_in_valid_spot:
                num_incorrect_count += 1

    return num_incorrect_count

def print_succ(state):
    """
    INPUT: A state (list of length 9)
    WHAT IT DOES: Prints the list of all the valid successors in the puzzle.
    """
    succ_states = get_succ(state)
    for succ_state in succ_states:
        print(succ_state, "h={}".format(get_manhattan_distance(succ_state)))

def print_count_succ(state):
    """
    INPUT: A state (list of length 9)
    WHAT IT DOES: Prints the list of all the valid successors in the puzzle along with count based heuristic
    """
    succ_states = get_succ(state)
    for succ_state in succ_states:
        print(succ_state, "h={}".format(get_count_heuristic(succ_state)))

def get_succ(state):
    """
    INPUT: A state (list of length 9)
    RETURNS: A list of all the valid successors in the puzzle (don't forget to sort the result as done below).
    """
    succ_states = []
    size = 3
    # Find the 1D index of all blank tiles (0)
    blank_indices = [i for i, tile in enumerate(state) if tile == 0]
    moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    for idx in blank_indices:
        row, col = idx // size, idx % size

        for dr, dc in moves:
            new_row, new_col = row + dr, col + dc

            if 0 <= new_row < size and 0 <= new_col < size:
                swap_idx = new_row * size + new_col
                # If the tile to swap with is also a blank, skip this move.
                if state[swap_idx] == 0:
                    continue
                new_state = list(state)
                new_state[idx], new_state[swap_idx] = new_state[swap_idx], new_state[idx]
                succ_states.append(new_state)

    return sorted(succ_states)

def solve(state, goal_state=[1, 2, 3, 4, 5, 6, 7, 0, 0]):
    """
    A* algorithm
    INPUT: An initial state (list of length 9)
    WHAT IT SHOULD DO: Prints a path of configurations from initial state to goal state along with h values,
        number of moves, and max queue number in the format specified.
    """
    pq = []
    # Use tuples for states (lists are unhashable and can't be keys/in sets)
    state_tuple = tuple(state)
    goal_tuple = tuple(goal_state)

    # g_costs maps: state -> g_cost (moves from start)
    # We use .get(key, default) for states not yet seen
    g_costs = {state_tuple: 0}

    # parent_map maps: child_state -> parent_state
    # Used to reconstruct the path
    parent_map = {state_tuple: None}

    # visited (or "closed set") stores nodes we have already processed
    visited = set()

    # Initial h and f costs
    h = get_manhattan_distance(state, goal_state)
    f = 0 + h  # g=0, f = g + h

    # Push the start state onto the queue
    # We store (f, state_tuple, g)
    heapq.heappush(pq, (f, state_tuple, 0))

    max_length = 0
    found_goal = False

    # A* Search Loop
    while pq:
        # Update max queue length
        max_length = max(max_length, len(pq))

        # Pop the state with the lowest f_cost
        f_cost, current_tuple, g_cost = heapq.heappop(pq)

        # We might have added this state multiple times with different f-costs
        # If we've already processed it (popped it), skip it.
        if current_tuple in visited:
            continue

        # Add to visited (closed set)
        visited.add(current_tuple)

        if current_tuple == goal_tuple:
            found_goal = True
            break

        current_state = list(current_tuple)
        for succ_state in get_succ(current_state):
            succ_tuple = tuple(succ_state)

            if succ_tuple in visited:
                continue

            new_g = g_cost + 1

            # Check if this is a new state or a better path (lower g)
            if new_g < g_costs.get(succ_tuple, float('inf')):
                # Update g_cost and parent
                g_costs[succ_tuple] = new_g
                parent_map[succ_tuple] = current_tuple

                # Calculate h and f costs
                h = get_manhattan_distance(succ_state, goal_state)
                new_f = new_g + h

                # Add the successor to the priority queue
                heapq.heappush(pq, (new_f, succ_tuple, new_g))

    state_info_list = []

    # Start at the goal and work backwards using the parent_map
    curr = goal_tuple
    while curr is not None:
        state_list = list(curr)
        g = g_costs[curr]
        h = get_manhattan_distance(state_list, goal_state)

        # Add (state, h, g) to the front of the list
        state_info_list.insert(0, (state_list, h, g))

        # Move to the parent
        curr = parent_map[curr]

    # build "state_info_list", for each "state_info" in the list, it contains "current_state", "h" and "move".
    # define and compute max length
    for state_info in state_info_list:
        current_state = state_info[0]
        h = state_info[1]
        move = state_info[2]
        print(current_state, "h={}".format(h), "moves: {}".format(move))
    print("Max queue length: {}".format(max_length))

if __name__ == "__main__":
    """ this part will not be graded."""
    print_succ([2,5,1,4,0,6,7,0,3])
    print()

    print_count_succ([2,5,1,4,0,6,7,0,3])
    print()

    solve([2,5,1,4,0,6,7,0,3])
    print()

    solve([4, 3, 0, 5, 1, 6, 7, 2, 0])
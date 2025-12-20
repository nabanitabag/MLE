import copy
import random
import time

class TeekoPlayer:
    """ An object representation for an AI game player for the game Teeko.
    """
    pieces = ['b', 'r']
    max_depth = 3

    def __init__(self):
        """ Initializes a TeekoPlayer object by randomly selecting red or black as its
        piece color.
        """
        self.board = [[' ' for j in range(5)] for i in range(5)]
        self.my_piece = random.choice(self.pieces)
        self.opp = self.pieces[0] if self.my_piece == self.pieces[1] else self.pieces[1]

    def make_move(self, state):
        """ 
        TODO: Selects a (row, col) space for the next move. You may assume that whenever
        this function is called, it is this player's turn to move.

        Args:
            state (list of lists): should be the current state of the game as saved in
                this TeekoPlayer object. Note that this is NOT assumed to be a copy of
                the game state and should NOT be modified within this method (use
                place_piece() instead). Any modifications (e.g. to generate successors)
                should be done on a deep copy of the state.

                In the "drop phase", the state will contain less than 8 elements which
                are not ' ' (a single space character).

        Return:
            move (list): a list of move tuples such that its format is
                    [(row, col), (source_row, source_col)]
                where the (row, col) tuple is the location to place a piece and the
                optional (source_row, source_col) tuple contains the location of the
                piece the AI plans to relocate (for moves after the drop phase). In
                the drop phase, this list should contain ONLY THE FIRST tuple.

        Note that without drop phase behavior, the AI will just keep placing new markers
            and will eventually take over the board. This is not a valid strategy and
            will earn you no points.
        """
        start_time = time.time()
        
        # Use max_value_with_move to get the best move
        # This conceptually calls max_value(state, 0) as the first call
        _, best_move = self.max_value_with_move(state, 0)
        
        # Safety check - if no move found, return first available move
        if best_move is None:
            moves = self.get_moves(state, self.my_piece)
            if moves:
                return moves[0]
            return [(0, 0)]
        
        return best_move

    def succ(self, state, my_piece): 
        """
        TODO: Generate a list of valid successors for the current game state 
        on placing your piece. (defined by self.my_piece)
        """
        successors = []
        
        # Count pieces on the board to determine phase
        piece_count = sum(1 for row in state for cell in row if cell != ' ')
        
        # Drop phase: less than 8 pieces on the board
        if piece_count < 8:
            # Add a new piece to any empty location
            for row in range(5):
                for col in range(5):
                    if state[row][col] == ' ':
                        # Create a deep copy of the state
                        new_state = copy.deepcopy(state)
                        new_state[row][col] = my_piece
                        successors.append(new_state)
        
        # Move phase: 8 pieces on the board
        else:
            # Find all pieces of the current player
            for row in range(5):
                for col in range(5):
                    if state[row][col] == my_piece:
                        # Find all adjacent unoccupied positions
                        # Adjacent means: up, down, left, right, and four diagonals
                        # No wrapping around edges
                        for dr in [-1, 0, 1]:
                            for dc in [-1, 0, 1]:
                                if dr == 0 and dc == 0:
                                    continue  # Skip the current position
                                
                                new_row = row + dr
                                new_col = col + dc
                                
                                # Check if the new position is within bounds
                                if 0 <= new_row < 5 and 0 <= new_col < 5:
                                    # Check if the new position is unoccupied
                                    if state[new_row][new_col] == ' ':
                                        # Create a deep copy and make the move
                                        new_state = copy.deepcopy(state)
                                        new_state[row][col] = ' '  # Remove piece from source
                                        new_state[new_row][new_col] = my_piece  # Place at destination
                                        successors.append(new_state)
        
        return successors
    
    def get_moves(self, state, my_piece):
        """
        Generate a list of valid moves (not states) for the current game state.
        Returns a list of moves in the format [(row, col), (source_row, source_col)] or [(row, col)]
        """
        moves = []
        
        # Count pieces on the board to determine phase
        piece_count = sum(1 for row in state for cell in row if cell != ' ')
        
        # Drop phase: less than 8 pieces on the board
        if piece_count < 8:
            # Add a new piece to any empty location
            for row in range(5):
                for col in range(5):
                    if state[row][col] == ' ':
                        moves.append([(row, col)])
        
        # Move phase: 8 pieces on the board
        else:
            # Find all pieces of the current player
            for row in range(5):
                for col in range(5):
                    if state[row][col] == my_piece:
                        # Find all adjacent unoccupied positions
                        for dr in [-1, 0, 1]:
                            for dc in [-1, 0, 1]:
                                if dr == 0 and dc == 0:
                                    continue
                                
                                new_row = row + dr
                                new_col = col + dc
                                
                                # Check if the new position is within bounds
                                if 0 <= new_row < 5 and 0 <= new_col < 5:
                                    # Check if the new position is unoccupied
                                    if state[new_row][new_col] == ' ':
                                        moves.append([(new_row, new_col), (row, col)])
        
        return moves
    
    def opponent_move(self, move):
        """ Validates the opponent's next move against the internal board representation.
        You don't need to touch this code.

        Args:
            move (list): a list of move tuples such that its format is
                    [(row, col), (source_row, source_col)]
                where the (row, col) tuple is the location to place a piece and the
                optional (source_row, source_col) tuple contains the location of the
                piece the AI plans to relocate (for moves after the drop phase). In
                the drop phase, this list should contain ONLY THE FIRST tuple.
        """
        # validate input
        if len(move) > 1:
            source_row = move[1][0]
            source_col = move[1][1]
            if source_row != None and self.board[source_row][source_col] != self.opp:
                self.print_board()
                print(move)
                raise Exception("You don't have a piece there!")
            if abs(source_row - move[0][0]) > 1 or abs(source_col - move[0][1]) > 1:
                self.print_board()
                print(move)
                raise Exception('Illegal move: Can only move to an adjacent space')
        if self.board[move[0][0]][move[0][1]] != ' ':
            raise Exception("Illegal move detected")
        # make move
        self.place_piece(move, self.opp)

    def place_piece(self, move, piece):
        """ Modifies the board representation using the specified move and piece

        Args:
            move (list): a list of move tuples such that its format is
                    [(row, col), (source_row, source_col)]
                where the (row, col) tuple is the location to place a piece and the
                optional (source_row, source_col) tuple contains the location of the
                piece the AI plans to relocate (for moves after the drop phase). In
                the drop phase, this list should contain ONLY THE FIRST tuple.

                This argument is assumed to have been validated before this method
                is called.
            piece (str): the piece ('b' or 'r') to place on the board
        """
        if len(move) > 1:
            self.board[move[1][0]][move[1][1]] = ' '
        self.board[move[0][0]][move[0][1]] = piece

    def print_board(self):
        """ Formatted printing for the board """
        for row in range(len(self.board)):
            line = str(row)+": "
            for cell in self.board[row]:
                line += cell + " "
            print(line)
        print("   A B C D E")

    
    def heuristic_game_value(self, state):
        # 1. Check Terminal State
        terminal_value = self.game_value(state)
        if terminal_value != 0:
            return float(terminal_value)
        
        # 2. Heuristic for non-terminal
        my_score = 0.0
        opp_score = 0.0
        
        for piece, score_multiplier in [(self.my_piece, 1), (self.opp, -1)]:
            
            # --- Horizontal ---
            for row in range(5):
                for col in range(2):
                    window = [state[row][col+i] for i in range(4)]
                    # Must have 3 pieces AND 1 empty space (not blocked by enemy)
                    if window.count(piece) == 3 and window.count(' ') == 1:
                        if score_multiplier == 1: my_score += 0.1
                        else: opp_score += 0.1
            
            # --- Vertical ---
            for row in range(2):
                for col in range(5):
                    # Create a list for the vertical window
                    window = [state[row+i][col] for i in range(4)]
                    if window.count(piece) == 3 and window.count(' ') == 1:
                        if score_multiplier == 1: my_score += 0.1
                        else: opp_score += 0.1
            
            # --- Main Diagonal ---
            for row in range(2):
                for col in range(2):
                    window = [state[row+i][col+i] for i in range(4)]
                    if window.count(piece) == 3 and window.count(' ') == 1:
                        if score_multiplier == 1: my_score += 0.1
                        else: opp_score += 0.1
            
            # --- Anti-Diagonal ---
            for row in range(2):
                for col in range(3, 5):
                    window = [state[row+i][col-i] for i in range(4)]
                    if window.count(piece) == 3 and window.count(' ') == 1:
                        if score_multiplier == 1: my_score += 0.1
                        else: opp_score += 0.1
            
            # --- 2x2 Squares ---
            for row in range(4):
                for col in range(4):
                    square_pieces = [
                        state[row][col], state[row][col+1],
                        state[row+1][col], state[row+1][col+1]
                    ]
                    # Even for squares, if the 4th spot is enemy, you can't win the square
                    if square_pieces.count(piece) == 3 and square_pieces.count(' ') == 1:
                        if score_multiplier == 1: my_score += 0.15
                        else: opp_score += 0.15
        
        # Piece count advantage (normalized) - Kept this same
        # This is mostly useful in drop phase
        my_pieces = sum(1 for row in state for cell in row if cell == self.my_piece)
        opp_pieces = sum(1 for row in state for cell in row if cell == self.opp)
        total_pieces = my_pieces + opp_pieces
        if total_pieces > 0:
            piece_advantage = (my_pieces - opp_pieces) / 8.0
            my_score += piece_advantage * 0.1 # Reduced weight slightly so positioning matters more
        
        heuristic_val = my_score - opp_score
        
        # CRITICAL: Clamp strictly less than 1.0 and greater than -1.0
        # If you return exactly 1.0, the Minimax might think it's an actual Win (Terminal state).
        # We want to distinguish "Looks really good" (0.99) from "I won" (1.0).
        return max(-0.99, min(0.99, heuristic_val))
 
    def game_value(self, state):
        """ 
        TODO: Checks the current board status for a win condition

        Args:
        state (list of lists): either the current state of the game as saved in
            this TeekoPlayer object, or a generated successor state.

        Returns:
            int: 1 if this TeekoPlayer wins, -1 if the opponent wins, 0 if no winner
        """
        # Check for win conditions for both players
        for piece in [self.my_piece, self.opp]:
            # Check horizontal lines (4 in a row)
            for row in range(5):
                for col in range(2):  # Only need to check starting positions 0-1 for 4 in a row
                    if (state[row][col] == piece and 
                        state[row][col+1] == piece and 
                        state[row][col+2] == piece and 
                        state[row][col+3] == piece):
                        return 1 if piece == self.my_piece else -1
            
            # Check vertical lines (4 in a row)
            for row in range(2):  # Only need to check starting positions 0-1 for 4 in a row
                for col in range(5):
                    if (state[row][col] == piece and 
                        state[row+1][col] == piece and 
                        state[row+2][col] == piece and 
                        state[row+3][col] == piece):
                        return 1 if piece == self.my_piece else -1
            
            # Check main diagonal (top-left to bottom-right)
            for row in range(2):
                for col in range(2):
                    if (state[row][col] == piece and 
                        state[row+1][col+1] == piece and 
                        state[row+2][col+2] == piece and 
                        state[row+3][col+3] == piece):
                        return 1 if piece == self.my_piece else -1
            
            # Check anti-diagonal (top-right to bottom-left)
            for row in range(2):
                for col in range(3, 5):  # Start from column 3 or 4
                    if (state[row][col] == piece and 
                        state[row+1][col-1] == piece and 
                        state[row+2][col-2] == piece and 
                        state[row+3][col-3] == piece):
                        return 1 if piece == self.my_piece else -1
            
            # Check 2x2 squares
            for row in range(4):  # 2x2 squares can start at rows 0-3
                for col in range(4):  # 2x2 squares can start at cols 0-3
                    if (state[row][col] == piece and 
                        state[row][col+1] == piece and 
                        state[row+1][col] == piece and 
                        state[row+1][col+1] == piece):
                        return 1 if piece == self.my_piece else -1
        
        return 0  # no winner yet
    
    def max_value(self, state, depth):
        """
        TODO: Complete the helper function to implement min-max as described in the writeup
        """
        # Check for terminal state
        terminal_val = self.game_value(state)
        if terminal_val != 0:
            return float(terminal_val)
        
        # Check depth limit
        if depth >= self.max_depth:
            return self.heuristic_game_value(state)
        
        # Get successors and find maximum value
        v = float('-inf')
        successors = self.succ(state, self.my_piece)
        
        for successor in successors:
            v = max(v, self.min_value(successor, depth + 1))
        
        return v
    
    def max_value_with_move(self, state, depth):
        """
        Helper function that returns both the value and the best move.
        Used at the root level (depth 0) to determine which move to make.
        This function implements the max player's turn and tracks which move leads to the best value.
        """
        # Check for terminal state
        terminal_val = self.game_value(state)
        if terminal_val != 0:
            return float(terminal_val), None
        
        # Check depth limit (shouldn't happen at root, but safety check)
        if depth >= self.max_depth:
            return self.heuristic_game_value(state), None
        
        # Get all possible moves for the current player (max player)
        moves = self.get_moves(state, self.my_piece)
        
        if not moves:
            return float('-inf'), None
        
        best_move = moves[0]
        best_value = float('-inf')
        
        # Evaluate each move - this is what max_value does, but we also track the move
        for move in moves:
            # Create the successor state for this move
            test_state = copy.deepcopy(state)
            
            # Apply the move to the test state
            if len(move) > 1:
                # Move phase: remove piece from source and place at destination
                source_row, source_col = move[1]
                dest_row, dest_col = move[0]
                test_state[source_row][source_col] = ' '
                test_state[dest_row][dest_col] = self.my_piece
            else:
                # Drop phase: just place the piece
                dest_row, dest_col = move[0]
                test_state[dest_row][dest_col] = self.my_piece
            
            # After our move, it's opponent's turn (min player)
            # This is equivalent to what max_value does internally
            value = self.min_value(test_state, depth + 1)
            
            if value > best_value:
                best_value = value
                best_move = move
        
        return best_value, best_move
    
    def min_value(self, state, depth):
        """
        Helper function for minimax - minimizes opponent's value
        """
        # Check for terminal state
        terminal_val = self.game_value(state)
        if terminal_val != 0:
            return float(terminal_val)
        
        # Check depth limit
        if depth >= self.max_depth:
            return self.heuristic_game_value(state)
        
        # Get successors and find minimum value
        v = float('inf')
        successors = self.succ(state, self.opp)
        
        for successor in successors:
            v = min(v, self.max_value(successor, depth + 1))
        
        return v



############################################################################
#
# THE FOLLOWING CODE IS FOR SAMPLE GAMEPLAY ONLY
#
############################################################################
def main():
    print('Hello, this is Samaritan')
    ai = TeekoPlayer()
    piece_count = 0
    turn = 0

    # drop phase
    while piece_count < 8 and ai.game_value(ai.board) == 0:

        # get the player or AI's move
        if ai.my_piece == ai.pieces[turn]:
            ai.print_board()
            move = ai.make_move(ai.board)
            ai.place_piece(move, ai.my_piece)
            print(ai.my_piece+" moved at "+chr(move[0][1]+ord("A"))+str(move[0][0]))
        else:
            move_made = False
            ai.print_board()
            print(ai.opp+"'s turn")
            while not move_made:
                player_move = input("Move (e.g. B3): ")
                while player_move[0] not in "ABCDE" or player_move[1] not in "01234":
                    player_move = input("Move (e.g. B3): ")
                try:
                    ai.opponent_move([(int(player_move[1]), ord(player_move[0])-ord("A"))])
                    move_made = True
                except Exception as e:
                    print(e)

        # update the game variables
        piece_count += 1
        turn += 1
        turn %= 2

    # move phase - can't have a winner until all 8 pieces are on the board
    while ai.game_value(ai.board) == 0:

        # get the player or AI's move
        if ai.my_piece == ai.pieces[turn]:
            ai.print_board()
            move = ai.make_move(ai.board)
            ai.place_piece(move, ai.my_piece)
            print(ai.my_piece+" moved from "+chr(move[1][1]+ord("A"))+str(move[1][0]))
            print("  to "+chr(move[0][1]+ord("A"))+str(move[0][0]))
        else:
            move_made = False
            ai.print_board()
            print(ai.opp+"'s turn")
            while not move_made:
                move_from = input("Move from (e.g. B3): ")
                while move_from[0] not in "ABCDE" or move_from[1] not in "01234":
                    move_from = input("Move from (e.g. B3): ")
                move_to = input("Move to (e.g. B3): ")
                while move_to[0] not in "ABCDE" or move_to[1] not in "01234":
                    move_to = input("Move to (e.g. B3): ")
                try:
                    ai.opponent_move([(int(move_to[1]), ord(move_to[0])-ord("A")),
                                    (int(move_from[1]), ord(move_from[0])-ord("A"))])
                    move_made = True
                except Exception as e:
                    print(e)

        # update the game variables
        turn += 1
        turn %= 2

    ai.print_board()
    if ai.game_value(ai.board) == 1:
        print("AI wins! Game over.")
    else:
        print("You win! Game over.")


if __name__ == "__main__":
    main()

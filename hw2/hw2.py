import string
import sys
import math

def get_parameter_vectors():
    '''
    This function parses e.txt and s.txt to get the  26-dimensional multinomial
    parameter vector (characters probabilities of English and Spanish) as
    descibed in section 1.2 of the writeup

    Returns: tuple of vectors e and s
    '''
    #Implementing vectors e,s as lists (arrays) of length 26
    #with p[0] being the probability of 'A' and so on
    e=[0]*26
    s=[0]*26

    with open('e.txt',encoding='utf-8') as f:
        for line in f:
            #strip: removes the newline character
            #split: split the string on space character
            char,prob=line.strip().split(" ")
            #ord('E') gives the ASCII (integer) value of character 'E'
            #we then subtract it from 'A' to give array index
            #This way 'A' gets index 0 and 'Z' gets index 25.
            e[ord(char)-ord('A')]=float(prob)
    f.close()

    with open('s.txt',encoding='utf-8') as f:
        for line in f:
            char,prob=line.strip().split(" ")
            s[ord(char)-ord('A')]=float(prob)
    f.close()

    return (e,s)
    
def shred(filename):
    '''
    This function parses a .txt file into a dict of character counts, where
    the input file may contain any printable ASCII characters and can be short 
    (e.g. a single word) or long (e.g. an article). Ignores case, i.e. merges 
    'A' and 'a' counts together, and so on (this is known as case-folding). 
    Only counts characters A to Z (after case-folding), ignoring all other 
    characters such as space, punctuations, etc.

    Sample Input/Output functionality:
    Input: "Hi! I'll go :-)"
    Output: {'A': 0, 'B': 0, 'C': 0, 'D': 0, 'E': 0, 'F': 0,
             'G': 1, 'H': 1, 'I': 2, 'J': 0, 'K': 0, 'L': 2,
             'M': 0, 'N': 0, 'O': 1, 'P': 0, 'Q': 0, 'R': 0,
             'S': 0, 'T': 0, 'U': 0, 'V': 0, 'W': 0, 'X': 0,
             'Y': 0, 'Z': 0}

    Returns: dict of character counts
    '''

    boc=dict()
    with open (filename,encoding='utf-8') as f:
        corpus=f.read()
    f.close()
    #convert all lowercase alphabets to uppercase
    corpus=corpus.upper()
    #initialize X
    for a in string.ascii_uppercase:
        boc[a]=0
    for c in corpus:
        if c in string.ascii_uppercase:
            boc[c]+=1
    return boc

def main():
    english_parameter_vector, spanish_parameter_vector = get_parameter_vectors()
    words = shred(filename=sys.argv[1])

    # part1
    english_result = words['A'] * math.log(float(english_parameter_vector[0]))
    spanish_result = words['A'] * math.log(float(spanish_parameter_vector[0]))

    print("Q1")
    print(f"{english_result:.4f}")
    print(f"{spanish_result:.4f}")

    # part2
    # Default priors
    english_prior_default = 0.6
    spanish_prior_default = 0.4

    # Get from command line if provided
    english_prior = float(sys.argv[2]) if len(sys.argv) > 3 else english_prior_default
    spanish_prior = float(sys.argv[3]) if len(sys.argv) > 3 else spanish_prior_default

    english_result = math.log(english_prior)
    for letter in string.ascii_uppercase:  # 'A'...'Z'
        english_result += words[letter] * math.log(float(english_parameter_vector[ord(letter) - ord('A')]))

    spanish_result = math.log(spanish_prior)
    for letter in string.ascii_uppercase:
        spanish_result += words[letter] * math.log(float(spanish_parameter_vector[ord(letter) - ord('A')]))

    print("Q2")
    print(f"{english_result:.4f}")
    print(f"{spanish_result:.4f}")

    # part3
    if (spanish_result - english_result) >= 100:
        prob_english = 0
    elif (spanish_result - english_result) <= -100:
        prob_english = 1
    else:
        prob_english = 1 / (1 + math.exp(spanish_result - english_result))

    print("Q3")
    print(f"{prob_english:.4f}")

if __name__ == "__main__":
    main()

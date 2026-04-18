# 🐍NumPy: The Backbone of Scientific Computing in Python(Part-3)

**Author:**       `Muhammad Mudassar Awan`  
**Role:**         `Aspiring AI Engineer`  
**Last Update:**  `2026‑04‑18`  

Welcome to this interactive journey through **NumPy**, the backbone of numerical computing in Python.  

This notebook is designed to give you a **hands-on tour of the most important NumPy functions** — from array creation and `reshaping`, to `np.view()`, `np.copy()`, and `Reversing of Array` and most `usefull Statistical Function`.



```python

import numpy as np           # Importing the NumPy library and giving it the alias 'np'
a = np.array([1, 2, 3, 4, 5])
print(a)
print(f"element at index 0 is {a[0]}")  # Access the first element
print(f"element at index -1 is {a[-1]}")  # Access the last element

```

    [1 2 3 4 5]
    element at index 0 is 1
    element at index -1 is 5
    

 ##  `np.reshape`

`np.reshape` allows us to change the shape of an existing NumPy array without altering its data.


```python
b = np.arange(2, 22, 2)  # Create an array of even numbers from 2 to 20 
print(f"Original array:\n{b}")
# Reshaping the array(b) into 5 rows and 2 columns into 2D Array
print(f"Reshaped array:\n{b.reshape(5, 2)}")  # Reshape the array into 5 rows and 2 columns

```

    Original array:
    [ 2  4  6  8 10 12 14 16 18 20]
    Reshaped array:
    [[ 2  4]
     [ 6  8]
     [10 12]
     [14 16]
     [18 20]]
    


```python
c = np.array([[ 2 , 4], # Created a 2D array with 5 rows and 2 columns
            [ 6 , 8],
            [10 , 12],
            [14 , 16],
            [18 , 20]])

print(f"2D Array:\n{c}")
print("---------------------------------------------------")
print(f"First row: {c[0]}")  # Access the first row
print(f"First element of the first row: {c[0][0]}")  # Access the first element of the first row
print(f"Elements greater than 10: {c[c > 10]}")  # Access elements greater than 10
print(f"First column: {c[:, 0]}")  # Access the first column
print(f"Second column: {c[:, 1]}")  # Access the second column
print(f"Elements equal to 8 or 14: {c[(c == 8) | (c == 14)]}")  # Access elements that are equal to 8 or 14
print(f"Elements equal to 10 and 20: {c[(c == 10) & (c == 20)]}")  # Access elements that are equal to 10 and 20 (which will return an empty array)
```

    2D Array:
    [[ 2  4]
     [ 6  8]
     [10 12]
     [14 16]
     [18 20]]
    ---------------------------------------------------
    First row: [2 4]
    First element of the first row: 2
    Elements greater than 10: [12 14 16 18 20]
    First column: [ 2  6 10 14 18]
    Second column: [ 4  8 12 16 20]
    Elements equal to 8 or 14: [ 8 14]
    Elements equal to 10 and 20: []
    

## Creating an Array from Another Array

We can generate new arrays from existing ones using slicing, copying, or functions like `np.array`.


```python
a = np.arange(1,11)
print(f"Original array:\n{a}")
print(f"Length of original array: {len(a)}")  # Length of the original array (a)
print("-----------------------")
# This is how we can make a new array with slicing the original array
b = a[0:5]  # Slicing the first 5 elements
print(f"New array b:\n{b}")
print(f"Length of b: {len(b)}")  # Length of the new array (b)
```

    Original array:
    [ 1  2  3  4  5  6  7  8  9 10]
    Length of original array: 10
    -----------------------
    New array b:
    [1 2 3 4 5]
    Length of b: 5
    


```python
a = np.arange(1,6) # Create an array of numbers from 1 to 5
print(f"a: {a}")
b = np.arange(6,11) # Create an array of numbers from 6 to 10
print(f"b: {b}")
c = np.vstack((a, b))  # Stacking arrays vertically
print(f"Vertically stacked array:\n{c}")
print("-------------------------------------------")
d = np.hstack((a, b)) # Stacking arrays horizontally
print(f"Horizontally stacked array:\n{d}")
print("-------------------------------------------")
d = d.reshape(5, 2)  # Reshaping the array into 5 rows and 2 columns
print(f"Reshaped array:\n{d}")
```

    a: [1 2 3 4 5]
    b: [ 6  7  8  9 10]
    Vertically stacked array:
    [[ 1  2  3  4  5]
     [ 6  7  8  9 10]]
    -------------------------------------------
    Horizontally stacked array:
    [ 1  2  3  4  5  6  7  8  9 10]
    -------------------------------------------
    Reshaped array:
    [[ 1  2]
     [ 3  4]
     [ 5  6]
     [ 7  8]
     [ 9 10]]
    

## Using `np.view()`

- `np.view()` creates a **new view** of the same data with a different data type or structure.  
- It does **not copy** the data; changes in the view affect the original array.  
- Useful for interpreting the same memory buffer in different ways.



```python
a = np.arange(5)
v = a.view()      # Create a view of the original array (v is a view of a)
print(f"View v:\n{v}")          # [0 1 2 3 4]
v[0] = 99         # Modifying the view will change the original array
print(f"origional array got changed {a} ")          # [99  1  2  3  4]  (original changed!)

```

    View v:
    [0 1 2 3 4]
    origional array got changed [99  1  2  3  4] 
    

## View with different dtype


```python
a = np.arange(8, dtype='int16')
v = a.view('int32')
print(v)

```

    [ 65536 196610 327684 458758]
    


```python
a = np.array([[1,2],[3,4]])
m = a.view(np.matrix)   # Create a matrix view of the array (m is a matrix view of a)
print(m)
print(type(m))    # <class 'numpy.matrix'>

```

    [[1 2]
     [3 4]]
    <class 'numpy.matrix'>
    

## Using `np.copy()`

- `np.copy()` creates a **new independent copy** of the array.  
- Unlike `.view()`, changes in the copied array do **not** affect the original.  
- Useful when you want to preserve the original data while working on a duplicate.



```python
# Original array
a = np.array([1, 2, 3, 4, 5])
print("Original a:", a)

# Create a copy
b = a.copy()        # Create a copy of the original array (b is a copy of a)
print("Copy b:", b)

# Modify the copy  
b[0] = 99               # Modifying the copy will NOT change the original array
print("Modified b:", b)

# Check original array
print("Original a after modifying b:", a)

```

    Original a: [1 2 3 4 5]
    Copy b: [1 2 3 4 5]
    Modified b: [99  2  3  4  5]
    Original a after modifying b: [1 2 3 4 5]
    

---
## Matrix / Matrices


```python
# Create a 2*3 Matrix 
a = np.array([[1, 2, 3], [4, 5, 6]]) 
print(a)
print(f'Dimension of a: {a.ndim}')  
```

    [[1 2 3]
     [4 5 6]]
    Dimension of a: 2
    


```python
# Creating a Matrix of big Dimension 
b = np.arange(0, 100, 2).reshape(5, 10) # Reshaping the array into 5 rows and 10 columns into 2D Array
print(b)
print(f"Number of dimensions of b: {b.ndim}")
```

    [[ 0  2  4  6  8 10 12 14 16 18]
     [20 22 24 26 28 30 32 34 36 38]
     [40 42 44 46 48 50 52 54 56 58]
     [60 62 64 66 68 70 72 74 76 78]
     [80 82 84 86 88 90 92 94 96 98]]
    Number of dimensions of b: 2
    


```python
b = np.arange(0, 100, 2).reshape(5, 10)
print(b)
print("----------")
# Slicing a Matrix
c = b[1:3, 3:5]  # Slicing the matrix to get a submatrix
print(f"Matrix c made by slicing from b \n{c}")
print("--------")
d = b[3:, 0:2]   # Slicing the matrix to get a submatrix starting from row 3 to the end and columns 0 to 1
print(f"Matric d made by slicing from b:\n {d}")
print("--------")
e = b[1:3, 1:3]  # Slicing the matrix to get a submatrix starting from row 1-3 and column 1 - 3
print(f"Matrix e made by slicing from b:\n {e}")

```

    [[ 0  2  4  6  8 10 12 14 16 18]
     [20 22 24 26 28 30 32 34 36 38]
     [40 42 44 46 48 50 52 54 56 58]
     [60 62 64 66 68 70 72 74 76 78]
     [80 82 84 86 88 90 92 94 96 98]]
    ----------
    Matrix c made by slicing from b 
    [[26 28]
     [46 48]]
    --------
    Matric d made by slicing from b:
     [[60 62]
     [80 82]]
    --------
    Matrix e made by slicing from b:
     [[22 24]
     [42 44]]
    

---
## Finding the max , min , sum of the matrix 


```python
k = np.arange(0,51, 2)
print(k)
print(f"maximum: {np.max(k)}")             # return the maximum value 
print(f"minimum: {np.min(k)}")             #  return the minimum value 
print(f"mean: {np.mean(k)}")               # return the mean 
print(f"median: {np.median(k)}")           # return the median 
print(f"standard deviation: {np.std(k)}")  # return the standard deviation
print(f"variance: {np.var(k)}")            # return the variance 
print(f"sum: {np.sum(k)}")                 # return the sum of all the elements 
print(f"product: {np.prod(k)}")            # return the product of all the elements
print(f"cumulative sum: {np.cumsum(k)}")         # return the cumulative sum 
print(f"cumulative product: {np.cumprod(k)}")    # return the cumulative product 
print(f"index of minimum value: {np.argmin(k)}") # return the index of the minimum value
print(f"index of maximum value: {np.argmax(k)}") # return the index of the maximum value 
print(f"indices that would sort the array: {np.argsort(k)}") # return the indices that would sort the array k
```

    [ 0  2  4  6  8 10 12 14 16 18 20 22 24 26 28 30 32 34 36 38 40 42 44 46
     48 50]
    maximum: 50
    minimum: 0
    mean: 25.0
    median: 25.0
    standard deviation: 15.0
    variance: 225.0
    sum: 650
    product: 0
    cumulative sum: [  0   2   6  12  20  30  42  56  72  90 110 132 156 182 210 240 272 306
     342 380 420 462 506 552 600 650]
    cumulative product: [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
    index of minimum value: 0
    index of maximum value: 25
    indices that would sort the array: [ 0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19 20 21 22 23
     24 25]
    

---
## 2D Example


```python
M = np.array([[1, 2, 3],
              [4, 5, 6]])

print(M[0])
print("---------")
print(M[1])

print("-----------------")
print("Sum (all):", np.sum(M))             # 21
print("Sum (axis=0):", np.sum(M, axis=0))  # [5 7 9]  (column-wise)
print("Sum (axis=1):", np.sum(M, axis=1))  # [6 15]   (row-wise)

print("------------------")
print("Cummulative Sum (axis=0):\n", np.cumsum(M, axis=0))

print("Cummulative Sum (axis=1):\n", np.cumsum(M, axis=1))

print("------------------")
print("Mean (axis=0):", np.mean(M, axis=0))  # [2.5 3.5 4.5]

```

    [1 2 3]
    ---------
    [4 5 6]
    -----------------
    Sum (all): 21
    Sum (axis=0): [5 7 9]
    Sum (axis=1): [ 6 15]
    ------------------
    Cummulative Sum (axis=0):
     [[1 2 3]
     [5 7 9]]
    Cummulative Sum (axis=1):
     [[ 1  3  6]
     [ 4  9 15]]
    ------------------
    Mean (axis=0): [2.5 3.5 4.5]
    

# Reversing an Array

- Arrays can be reversed using slicing (`[::-1]`) and by  `np.flip( )`.  
- This creates a new array with elements in reverse order.  
- The original array remains unchanged unless reassigned.



```python
a = np.arange(1, 15)
print(a)
print('---------------------------------')
print(f"reversed Array: {np.flip(a)}")  # Flip the array (reverse the order of elements)
```

    [ 1  2  3  4  5  6  7  8  9 10 11 12 13 14]
    ---------------------------------
    reversed Array: [14 13 12 11 10  9  8  7  6  5  4  3  2  1]
    


```python
a = np.arange(1, 31).reshape(3, 10 )
print(f"\tOriginal Matrix:\n{a}")
print("--------------------------------")
print(f"\tFlipped Matrix:\n{np.flip(a)}")
print("--------------------------------")
print(f"\tFlipped Matrix along rows (axis=0):\n{np.flip(a, axis=0)}")
print("--------------------------------")
print(f"\tFlipped Matrix along columns (axis=1):\n{np.flip(a, axis=1)}")  # Flip the Matrix along the second axis (columns)
```

    	Original Matrix:
    [[ 1  2  3  4  5  6  7  8  9 10]
     [11 12 13 14 15 16 17 18 19 20]
     [21 22 23 24 25 26 27 28 29 30]]
    --------------------------------
    	Flipped Matrix:
    [[30 29 28 27 26 25 24 23 22 21]
     [20 19 18 17 16 15 14 13 12 11]
     [10  9  8  7  6  5  4  3  2  1]]
    --------------------------------
    	Flipped Matrix along rows (axis=0):
    [[21 22 23 24 25 26 27 28 29 30]
     [11 12 13 14 15 16 17 18 19 20]
     [ 1  2  3  4  5  6  7  8  9 10]]
    --------------------------------
    	Flipped Matrix along columns (axis=1):
    [[10  9  8  7  6  5  4  3  2  1]
     [20 19 18 17 16 15 14 13 12 11]
     [30 29 28 27 26 25 24 23 22 21]]
    

##  🤝 Connect With Me



```python
AUTHOR_NAME   = "Muhammad Mudassar Awan"
GITHUB_HANDLE = "mudassar-awan"
KAGGLE_HANDLE = "mudasarawan"
LINKEDIN_HANDLE = "mudassar-awan-"

print(f"👋 You can connect me on these platform")
print(f"🔗 GitHub : https://github.com/{GITHUB_HANDLE}")
print(f"🔗 Kaggle : https://kaggle.com/{KAGGLE_HANDLE}")
print(f"🔗 LinkedIn : https://www.linkedin.com/in/{LINKEDIN_HANDLE}")
```

    👋 You can connect me on these platform
    🔗 GitHub : https://github.com/mudassar-awan
    🔗 Kaggle : https://kaggle.com/mudasarawan
    🔗 LinkedIn : https://www.linkedin.com/in/mudassar-awan-
    

## 🙌 Thanks for Exploring NumPy with Us!

I hope this notebook helped you get a clear, practical feel for NumPy’s most essential functions.  
If you found it useful,please do upvote and  feel free to  **fork this notebook** and build on it with your own experiments.  

💡 Got questions, ideas, or feedback? Drop them in the comments — I’d love to hear from you!  

Let’s keep learning and sharing together 🚀

Happy Coding Journey!

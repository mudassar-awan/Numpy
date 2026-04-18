# 🐍NumPy: The Backbone of Scientific Computing in Python(Part-1)
**Author:** Muhammad Mudassar Awan  
**Role:** Aspiring AI Engineer  
**Last Update:** 2026‑04‑13  

A **visual, beginner‑friendly tour** through the most common built‑in NumPy array/Matrix Attributes methods and functions.  

This notebook is designed to help learners understand array/Matix creation, manipulation, and initialization in a clear, practical way.

This Notebook  also shows some attributes and functions explained with clear examples

---

### 📖 How to Use
- ▶️ **Run each cell** and observe the output 👀  
- 💬 If you have any questions, please ask in the **comment box**  
- ⭐ Consider **forking and upvoting** if you find this helpful — it motivates further contributions!  

---



## 📊Introduction to  NumPy: 
NumPy (Numerical Python) is a powerful library for numerical and scientific computing.
It provides:

⚡ Fast array operations (multi-dimensional arrays, matrices)

🔄 Broadcasting & vectorization (write clean code without loops)

📈 Mathematical functions (linear algebra, statistics, Fourier transforms)

🧮 Efficient memory handling (choose precise data types for performance)

👉 In short: NumPy is the foundation of data science, machine learning, and AI workflows in Python. Most libraries like Pandas, Sciikit-Learn, and TensorFlow are built on top of it.


```python
# command for installing numpy
!pip install numpy
```

    Requirement already satisfied: numpy in c:\users\pc\miniconda3\envs\pythoncodanics\lib\site-packages (2.2.6)
    


```python
import numpy as np #np is the  alias for numpy
```

## 📦 What is an Array?

An **array** is a way to store multiple values together in an organized structure.  
In **NumPy**, arrays are powerful because they:

- Hold elements of the same type (e.g., all integers or all floats).  
- Can be **1D (vector)**, **2D (matrix)**, or **multi‑dimensional (tensor)**.  
- Support **fast operations** like addition, multiplication, slicing, and reshaping.  
- Are stored efficiently in memory for high‑performance computing.  

👉 Think of arrays as the **building blocks of data science and AI workflows** — simple, structured, and lightning‑fast.

---


## 🔢 np.arange() — Quick Array Generator
np.arange() is a NumPy function used to create arrays with evenly spaced values.

It works like Python’s built-in range(), but returns a NumPy array instead of a list.


```python
a = np .arange(6)        # arange is used to create an array of numbers from 0 to 5
print(a)
print(a.shape)           # shape is used to get the shape of the array
print(a.ndim)            # ndim is used to get the number of dimensions of the array
```

    [0 1 2 3 4 5]
    (6,)
    1
    

Use **np.arange()** when you need quick sequences of numbers for indexing, iteration, or building test arrays.

---
## 🧮 np.array() — Core of NumPy
np.array() is the fundamental way to create arrays in NumPy.
It converts Python lists (or other sequences) into NumPy arrays, which are faster, more powerful, and support multi-dimensional operations.


```python
a = np.array([1,2,3,4]) # creating a 1D array using array function
print(a)
print(a[0])                          # accessing 0th element of array  
a[0] = 100                           # changing 0th element of array to 100
print(a)
print(f"Dimension of a: {a.ndim}")   # ndim is used to get the number of dimensions of the array
```

    [1 2 3 4]
    1
    [100   2   3   4]
    Dimension of a: 1
    

---


```python
# 1D array
a = np.array([1, 2, 3]) # creating a 1D array using array function
print(a)   
print(f'shape of a: {a.shape}') # shape is used to get the shape of the array
print(f"Dimension of a: {a.ndim}") # ndim is used to get the
print('---------------------------------')
# 2D array (matrix)
b = np.array([[1, 2, 3], # creating a 2D array (matrix) using array function
              [4, 5, 6]])
print(f"\t 2D Matix:\n{b}")
print(f'shape of b: {b.shape}') # shape is used to get the shape of the array
print(f"Dimension of b: {b.ndim}") # ndim is used to get the
```

    [1 2 3]
    shape of a: (3,)
    Dimension of a: 1
    ---------------------------------
    	 2D Matix:
    [[1 2 3]
     [4 5 6]]
    shape of b: (2, 3)
    Dimension of b: 2
    

---
## 🧩 Two‑Dimensional Arrays in NumPy
A 2D array (matrix) is simply an array with rows and columns.

It’s the most common structure for representing tabular data, images, or mathematical matrices.


```python
# Example: 2 rows × 3 columns
M = np.array([[1, 2, 3],
              [4, 5, 6]])

print(M)
print(f"Shape of M: {M.shape}")  # Output: (2, 3)
print(f"Number of dimensions of M: {M.ndim}")  # Output: 2

```

    [[1 2 3]
     [4 5 6]]
    Shape of M: (2, 3)
    Number of dimensions of M: 2
    

---


```python
a = np .arange(6)     # creating a 1D array using arange function
a2 = a[np.newaxis,:]  # adding new row axis to array
print(a2)
print(f'shape of a2: {a2.shape}')  # shape of a2 is (1, 6) because we added new row axis to array
a3 = a[:,np.newaxis]  # adding new column axis to array
print(a3)
print(f'shape of a3: {a3.shape}') # shape of a3 is (6, 1) because we added new column axis to array
```

    [[0 1 2 3 4 5]]
    shape of a2: (1, 6)
    [[0]
     [1]
     [2]
     [3]
     [4]
     [5]]
    shape of a3: (6, 1)
    

---
## 🧊 Three‑Dimensional Arrays in NumPy
A 3D array extends the idea of 2D matrices into an extra dimension — think of it as a stack of matrices (like pages in a book or layers in a cube).


```python
A = np.array([      # Shape: (2 blocks, 2 rows, 3 columns)
    [[1, 2, 3],     # Block 0, Row 0
     [4, 5, 6]],    # Block 0, Row 1

    [[7, 8, 9],     # Block 1, Row 0
     [10, 11, 12]]  # Block 1, Row 1
])

print("3D Array:\n", A)
print("-------------------")
print("Shape:", A.shape)   

# Accessing elements:
print("Element at [0,1,2]:", A[0, 1, 2])   # Block 0, Row 1, Col 2 → 6

# Accessing an entire block (2D matrix)
print("First block:\n", A[0])

# Accessing all blocks, row 1, all columns
print("Row 1 across all blocks:\n", A[:, 1, :])

```

    3D Array:
     [[[ 1  2  3]
      [ 4  5  6]]
    
     [[ 7  8  9]
      [10 11 12]]]
    -------------------
    Shape: (2, 2, 3)
    Element at [0,1,2]: 6
    First block:
     [[1 2 3]
     [4 5 6]]
    Row 1 across all blocks:
     [[ 4  5  6]
     [10 11 12]]
    

---
## ➕ np.newaxis — Adding Dimensions
np.newaxis is used to increase the dimensions of an array by one.

It’s often applied for reshaping, broadcasting, or preparing data for machine learning models.


```python
a = np.array([1, 2, 3])   # Shape: (3,)

# Add a new axis → convert 1D to 2D (row vector)
row_vec = a[np.newaxis, :]  # adding new row axis to array
print("Row vector:\n", row_vec)
print("Shape:", row_vec.shape)   # (1, 3)
print(f"dimension of row_vec: {row_vec.ndim}") # dimension of row_vec is 2 because we added new row axis to array   

print('---------------------------------')
# Add a new axis → convert 1D to 2D (column vector)
col_vec = a[:, np.newaxis]  # adding new column axis to array
print("Column vector:\n", col_vec)
print("Shape:", col_vec.shape)   # (3, 1)
print(f"dimension of col_vec: {col_vec.ndim}") # dimension of col_vec is 2 because we added new column axis to array   

print('---------------------------------')
# Add multiple new axes → 3D array
threeD = a[np.newaxis, :, np.newaxis]
print("3D array shape:", threeD.shape)   # (1, 3, 1)
print(f"dimension of threeD: {threeD.ndim}") # dimension of threeD is 3 because we added two new axes to array

```

    Row vector:
     [[1 2 3]]
    Shape: (1, 3)
    dimension of row_vec: 2
    ---------------------------------
    Column vector:
     [[1]
     [2]
     [3]]
    Shape: (3, 1)
    dimension of col_vec: 2
    ---------------------------------
    3D array shape: (1, 3, 1)
    dimension of threeD: 3
    


```python
a = np.arange(6)     # creating a 1D array using arange from 0 to 5
print(f"\t1D array\n{a}:")
print(f'shape of a: {a.shape}') # shape of a is (6,) because it is a 1D array
print(f"dimension of a: {a.ndim}") # dimension of a is 1 because it is a 1D array

a2 = a[np.newaxis,:]  # adding new row axis to array it become two dimensional array
print(f"\t2D array\n{a2}:")
print(f'shape of a2: {a2.shape}') # shape of a2 is (1, 6) because we added new row axis to array
print(f"dimension of a2: {a2.ndim}") # dimension of a2 is 2 because we added new row axis to array

a3 = a2[np.newaxis,:]  # adding new row axis to array it become three dimensional array
print(f"\t3D array\n{a3}:")
print(f'shape of a3: {a3.shape}') # shape of a3 is (1, 1, 6) because we added new row axis to array two times
print(f"dimension of a3: {a3.ndim}") # dimension of a3 is 3 because we added two new axes to array
```

    	1D array
    [0 1 2 3 4 5]:
    shape of a: (6,)
    dimension of a: 1
    	2D array
    [[0 1 2 3 4 5]]:
    shape of a2: (1, 6)
    dimension of a2: 2
    	3D array
    [[[0 1 2 3 4 5]]]:
    shape of a3: (1, 1, 6)
    dimension of a3: 3
    

---


```python
a = np.array([1,2,3,4]) # creating 1D array with 4 elements
print(f"\t1D array\n{a}:")
print(f'shape of a: {a.shape}') # shape of array is 1D array
print(f"data-type of a: {a.dtype}") # data type of array is int64

b = np.array([(1,2,3,4),(5,6,7,8)]) # creating 2D array with 2 rows and 4 columns
print(f"\t2D array\n{b}:")
print(f"shape of b: {b.shape}") # shape of array is 2D array
print(f"data type of b: {b.dtype}") # data type of array is int64
```

    	1D array
    [1 2 3 4]:
    shape of a: (4,)
    data-type of a: int64
    	2D array
    [[1 2 3 4]
     [5 6 7 8]]:
    shape of b: (2, 4)
    data type of b: int64
    

---
## 🟦 np.zeros() — Create Arrays Filled with Zeros
np.zeros() is used to create arrays of any shape, filled entirely with zeros.

It’s handy for initializing arrays before filling them with data.

**📌 Syntax**

- **np.zeros(shape, dtype=float)**
  
**shape** → tuple defining dimensions (e.g., (3, 4) for 3×4 array)

**dtype** → optional data type (default = float)


```python
a = np.zeros(5)                    # 1D array of 5 zeros
print(a)   
print(f'shape of a: {a.shape}') # shape of a is (5,) because it is a 1D array
print(f'dimension of a: {a.ndim}') # dimension of a is 1 because it is a 1D array
print('---------------------------------')

b = np.zeros((3, 4), dtype=int)   # 2D array (3 rows × 4 columns)
print(b)
print(f"shape of b: {b.shape}") # shape of b is (3, 4) because it is a 2D array
print(f"dimension of b: {b.ndim}") # dimension of b is 2 because it is a 2D array
print('---------------------------------')

c = np.zeros((2, 2, 3))     # 3D array (2 blocks × 2 rows × 3 columns)
print(c)
print(f"shape of c: {c.shape}") # shape of c is (2, 2, 3) because it is a 3D array
print(f"dimension of c: {c.ndim}") # dimension of c is 3


```

    [0. 0. 0. 0. 0.]
    shape of a: (5,)
    dimension of a: 1
    ---------------------------------
    [[0 0 0 0]
     [0 0 0 0]
     [0 0 0 0]]
    shape of b: (3, 4)
    dimension of b: 2
    ---------------------------------
    [[[0. 0. 0.]
      [0. 0. 0.]]
    
     [[0. 0. 0.]
      [0. 0. 0.]]]
    shape of c: (2, 2, 3)
    dimension of c: 3
    

**✅ Key takeaway:**  
np.zeros() quickly generates arrays of any dimension filled with zeros — perfect for placeholders or initialization before computation.

---
## ⚪ np.ones() — Create Arrays Filled with Ones
np.ones() is used to create arrays of any shape, filled entirely with ones.

It’s often used for initialization, masks, or placeholders in numerical computations.


```python
import numpy as np

# 1D array of 5 ones
a = np.ones(5)
print(f"\t 1D Array a: \n{a}")
print(f'shape of a: {a.shape}') # shape of a is (5,) because it is a 1D array
print(f'dimension of a: {a.ndim}') # dimension of a is 1 because it is a 1D array
print('---------------------------------')


# 2D array (3 rows × 4 columns)
b = np.ones((3, 4), dtype=int)
print(f"\t 2D Array b: \n{b}")
print(f"shape of b: {b.shape}") # shape of b is (3, 4) because it is a 2D array
print(f"dimension of b: {b.ndim}") # dimension of b is 2 because it is a 2D array
print('---------------------------------')

# 3D array (2 blocks × 2 rows × 3 columns)
c = np.ones((2, 2, 3))
print(f"\t 3D Array c: \n{c}")
print(f"shape of c: {c.shape}") # shape of c is (2, 2, 3) because it is a 3D array
print(f"dimension of c: {c.ndim}") # dimension of c is 3 because it is a 3D array
```

    	 1D Array a: 
    [1. 1. 1. 1. 1.]
    shape of a: (5,)
    dimension of a: 1
    ---------------------------------
    	 2D Array b: 
    [[1 1 1 1]
     [1 1 1 1]
     [1 1 1 1]]
    shape of b: (3, 4)
    dimension of b: 2
    ---------------------------------
    	 3D Array c: 
    [[[1. 1. 1.]
      [1. 1. 1.]]
    
     [[1. 1. 1.]
      [1. 1. 1.]]]
    shape of c: (2, 2, 3)
    dimension of c: 3
    

---


```python
ones = np.ones((3,3,3)) # creating 3D array with 3 rows and 3 columns and 3 depth filled with ones
print(ones)
print(f"shape of ones: {ones.shape}") # shape of array   
print(f"dimension of ones: {ones.ndim}") # number of dimensions of array is 3D array
print(f"data type of ones: {ones.dtype}") # data type of array is float64
```

    [[[1. 1. 1.]
      [1. 1. 1.]
      [1. 1. 1.]]
    
     [[1. 1. 1.]
      [1. 1. 1.]
      [1. 1. 1.]]
    
     [[1. 1. 1.]
      [1. 1. 1.]
      [1. 1. 1.]]]
    shape of ones: (3, 3, 3)
    dimension of ones: 3
    data type of ones: float64
    

---
## 🟨 np.full() — Create Arrays with a Constant Value
np.full() creates arrays of any shape, filled with a specific constant value.

It’s useful when you need arrays initialized with something other than zeros or ones.
- **📌 Syntax**
**np.full(shape, fill_value, dtype=None)**
- **shape** → tuple defining dimensions (e.g., (2, 3) for 2×3 array)

- **fill_value** → the constant value to fill the array with

- **dtype** → optional data type


```python
# 1D array of 5 filled with 7
a = np.full(5, 7)
print(a)  
full = np.full((2,4),3.5) # creating 2D array with 2 rows and 4 columns filled with 3.5
print(full)
print(full.shape) # shape of array is 2D array
print(full.ndim) # number of dimensions of array is 2D array
full.dtype # data type of array is float64
```

    [7 7 7 7 7]
    [[3.5 3.5 3.5 3.5]
     [3.5 3.5 3.5 3.5]]
    (2, 4)
    2
    




    dtype('float64')



---
## 👁️ np.eye() — Identity Matrix Generator
np.eye() creates a 2D identity matrix — a square matrix with ones on the main diagonal and zeros elsewhere.

It’s widely used in linear algebra and machine learning.

**📌 Syntax**
- **np.eye(N, M=None, k=0, dtype=float)**
- **N** → number of rows

- **M** → number of columns (default = N, so square matrix)

- **k** → index of the diagonal (default = 0 → main diagonal)

- **dtype** → optional data type


```python
identity = np.eye(4) # creating 2D array with 4 rows and 4 columns filled with 1 on diagonal and 0 elsewhere
print(identity)
print(f"shape of identity: {identity.shape}") # shape of Matrix is (4, 4) because it is a 2D array
print(f"dimension of identity: {identity.ndim}") # number of dimensions of array is 2D array
print(f"type of identity: {type(identity)}") # type of array is numpy.ndarray
print(f"data type of identity: {identity.dtype}")
```

    [[1. 0. 0. 0.]
     [0. 1. 0. 0.]
     [0. 0. 1. 0.]
     [0. 0. 0. 1.]]
    shape of identity: (4, 4)
    dimension of identity: 2
    type of identity: <class 'numpy.ndarray'>
    data type of identity: float64
    

---
## 📐 np.diag() — Diagonal Arrays and Matrices
np.diag() is used to extract or create diagonals from arrays.
It works in two main ways:

**📌 Syntax**
- **np.diag(v, k=0)**
- **v** → input array or list
- **k** → diagonal index (default = 0 → main diagonal)


```python
c = np.diag((1, 2, 3, 4)) # creating 2D array with 4 rows and 4 columns filled with values on diagonal and 0 elsewhere
print(c)
```

    [[1 0 0 0]
     [0 2 0 0]
     [0 0 3 0]
     [0 0 0 4]]
    

---
## 📏 np.linspace() — Evenly Spaced Numbers
np.linspace() generates an array of evenly spaced numbers over a specified interval.

Unlike np.arange, which uses a step size, np.linspace uses the number of samples you want.

**📌 Syntax**
**np.linspace(start, stop, num=50, endpoint=True, dtype=None)**
- **start** → starting value
- **stop** → ending value
- **num** → number of samples (default = 50)
- **endpoint** → include stop value (default = True)
- **dtype** → optional data type


```python
k = np.linspace(0,1,5) # creating 1D array with values from 0 to 1 with 5 equally spaced values
print(k)
```

    [0.   0.25 0.5  0.75 1.  ]
    

---
## 📈 np.logspace() — Logarithmically Spaced Numbers
np.logspace() generates numbers that are evenly spaced on a log scale.

It’s useful when working with exponential ranges, plotting data on logarithmic axes, or testing algorithms across magnitudes.

**📌 Syntax**
**np.logspace(start, stop, num=50, base=10.0, dtype=None)**
- **start** → exponent of the starting value
- **stop** → exponent of the ending value
- **num** → number of samples (default = 50)
- **base** → logarithmic base (default = 10)
- **dtype** → optional data type


```python
m = np.logspace(1, 10, 5) # creating 1D array with values from 10^1 to 10^10 with 5 equally spaced values
print(m)
```

    [1.00000000e+01 1.77827941e+03 3.16227766e+05 5.62341325e+07
     1.00000000e+10]
    

---
## 🎲 np.random.rand() — Random Numbers in [0, 1)
np.random.rand() generates random numbers between 0 (inclusive) and 1 (exclusive), drawn from a uniform distribution.

It’s commonly used for simulations, testing, and initializing arrays with random values.

**📌 Syntax**
- **np.random.rand(d0, d1, ..., dn)**
- d0, d1, …, dn → dimensions of the output array


```python
n = np.random.rand(2,2)
print(n)
```

    [[0.26491489 0.03571327]
     [0.46621325 0.75912811]]
    

---
## 🎲 np.random.randint() — Random Integers
np.random.randint() generates random integers from a specified range.
It’s useful for simulations, sampling, and creating test datasets.

**📌 Syntax**
- **np.random.randint(low, high=None, size=None, dtype=int)**
- **low** → lowest integer (inclusive)
- **high** → highest integer (exclusive). If None, range is [0, low)
- **size** → shape of the output array
- **dtype** → optional data type (default = int)


```python
b = np.random.randint(2, 10, size=(2, 3)) # creating 2D array with 2 rows and 3 columns filled with random integers from 2 to 10
print(b)
```

    [[8 3 7]
     [4 4 3]]
    

---
## 📊 np.random.randn() — Random Numbers from Normal Distribution
np.random.randn() generates random numbers from a standard normal distribution (mean = 0, variance = 1).

This is different from np.random.rand(), which generates numbers uniformly between 0 and 1.

**📌 Syntax**
- **np.random.randn(d0, d1, ..., dn)**
- d0, d1, …, dn → dimensions of the output array


```python
h = np.random.randn(2,2) # creating 2D array with 2 rows and 2 columns filled with random numbers from normal distribution
print(h)
```

    [[-1.15757772 -0.06205755]
     [ 2.36940879  0.01430498]]
    

---
## 🎲 np.random.random() — Random Floats in [0, 1)
np.random.random() generates random floating‑point numbers between 0 (inclusive) and 1 (exclusive).

It’s similar to np.random.rand(), but the way you specify the shape is slightly different.

**📌 Syntax**
- **np.random.random(size=None)**
- size → shape of the output array (tuple or int). If None, returns a single float.


```python
v = np.random.random((3,2))
print(v)
```

    [[0.63705547 0.87763606]
     [0.14389184 0.68932131]
     [0.56973196 0.24324903]]
    

---
## Important NumPy Array Attributes
Here are the most useful attributes you’ll use 👇


```python
a = np.array([[1,2,3],[4,5,6]])
print(a)
print(f"Number of dimensions: {a.ndim}")     # it gives the number of dimensions of array
print(f"Shape: {a.shape}")    # it gives the shape of array
print(f"Size: {a.size}")     # it gives the total number of elements in array
print(f"Data type: {a.dtype}")    # it gives the data type of array
print(f"Length: {len(a)}")     # it gives the length of array
print(f"Item size: {a.itemsize}") # it gives the size of each element in bytes
print(f"Total bytes: {a.nbytes}")   # it gives the total number of bytes consumed by array
print(f"Transpose: {a.T}")        # it gives the transpose of the Array
print(f"Transposed shape: {a.T.shape}")  # it gives the shape of transposed array  
print(f"Transposed dimensions: {a.T.ndim}")   # it gives the number of dimensions of transposed array
print(f"Transposed size: {a.T.size}")   # it gives the total number of elements in transposed array
print(f"Transposed data type: {a.T.dtype}")  # it gives the data type of transposed array
print(f"Transposed item size: {a.T.itemsize}") # it gives the size of each element in transposed array in bytes
print(f"Strides: {a.strides}") # it gives the number of bytes to step in each dimension when traversing an array
```

    [[1 2 3]
     [4 5 6]]
    Number of dimensions: 2
    Shape: (2, 3)
    Size: 6
    Data type: int64
    Length: 2
    Item size: 8
    Total bytes: 48
    Transpose: [[1 4]
     [2 5]
     [3 6]]
    Transposed shape: (3, 2)
    Transposed dimensions: 2
    Transposed size: 6
    Transposed data type: int64
    Transposed item size: 8
    Strides: (24, 8)
    

---
## Numpy Arrays Basic Operations


```python
a = np.array([1,2,3,4])
b = np.array([5,6,7,8])
print(a + b) # it gives the element wise addition of two arrays
print(a - b) # it gives the element wise subtraction of two arrays
print(a * b) # it gives the element wise multiplication of two arrays   
print(a / b) # it gives the element wise division of two arrays
print(a ** 2) # it gives the element wise square of array (a raised to the power of 2)
print(b ** 2) # it gives the element wise square of array (b raised to the power of 2)

```

    [ 6  8 10 12]
    [-4 -4 -4 -4]
    [ 5 12 21 32]
    [0.2        0.33333333 0.42857143 0.5       ]
    [ 1  4  9 16]
    [25 36 49 64]
    

---


```python
a = np.array([1,2,3,4])
b = np.array([[5,6,7,8],[2,3,4,5]])
print(f"\tsum of a + b: \n{a + b}\n") # it gives the element wise addition of two arrays
#sum = np.add(a,b) # it gives the element wise addition of two arrays
#print(sum)
print(f"\ta - b:\n {a - b}\n") # it gives the element wise subtraction of two arrays
#sub = np.subtract(a,b) # it gives the element wise subtraction of two arrays
#print(sub)
print(f"\ta * b: \n{a * b}\n") # it gives the element wise multiplication of two arrays 
#mul = np.multiply(a,b) # it gives the element wise multiplication of two arrays
#print(mul)  
print(f"\ta / b: \n{a / b}\n") # it gives the element wise division of two arrays
print(f"\ta ** 2: \n{a ** 2}\n") # it gives the element wise square of array (a raised to the power of 2)
print(f"\tb ** 2: \n{b ** 2}\n") # it gives the element wise square of array (b raised to the power of 2)

```

    	sum of a + b: 
    [[ 6  8 10 12]
     [ 3  5  7  9]]
    
    	a - b:
     [[-4 -4 -4 -4]
     [-1 -1 -1 -1]]
    
    	a * b: 
    [[ 5 12 21 32]
     [ 2  6 12 20]]
    
    	a / b: 
    [[0.2        0.33333333 0.42857143 0.5       ]
     [0.5        0.66666667 0.75       0.8       ]]
    
    	a ** 2: 
    [ 1  4  9 16]
    
    	b ** 2: 
    [[25 36 49 64]
     [ 4  9 16 25]]
    
    

---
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
    

---
## 🙏 Thank You for Visiting!

If you found this notebook helpful:  
- ⭐ **Please consider forking and upvoting** — it really motivates me to share more!  
- 💬 **Feel free to ask any questions** in the comments; I’ll be glad to help.  
- 👨‍💻 **Happy coding!** Keep experimenting, learning, and building amazing things. 🚀


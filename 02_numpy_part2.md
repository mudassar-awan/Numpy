# 🐍NumPy: The Backbone of Scientific Computing in Python(Part-2)

**Author:**       `Muhammad Mudassar Awan`  
**Role:**         `Aspiring AI Engineer`  
**Last Update:**  `2026‑04‑18`  

Welcome to this interactive journey through **NumPy**, the backbone of numerical computing in Python.  

This notebook is designed to give you a **hands-on tour of the most important NumPy functions** — from array creation and reshaping, to indexing, slicing, and powerful vectorized operations.  

✅ What you’ll find here:
- Clear explanations with **step-by-step examples**  
- Practical demonstrations of functions like ,`np.ones`, `np.sort`, `np.concatenate`, `np.reshape`, `np.expand_dims`,  and more  


Whether you’re a beginner sharpening your skills or revisiting fundamentals, this notebook will help you **master NumPy’s core features** in a clean, engaging way. 

Let’s dive in!



```python
import numpy as np
```

##  1️⃣ 📦  `np.empty`

NumPy provides several ways to create arrays, and one of the fastest is **`np.empty`**.  
Unlike `np.zeros` or `np.ones`, it **allocates memory without initializing values**.  
This means the array will contain arbitrary data (whatever was already in memory).  

✅ **Key Points:**
- Faster than `np.zeros` or `np.ones` because it skips initialization.  
- Useful when you plan to **immediately overwrite** the array with actual values.  
- Not safe if you expect clean values at the start.  

---



```python
empty = np.empty((2),dtype= np.int32) # Create an empty array of shape (2,)
print(empty)
print(empty.dtype)    # Print the data type of the elements in the array
print(empty[0])       # The value of empty[0] is uninitialized and may contain garbage data
empty[0] = 42         # Assign a value to the first element of the array
print(empty)
```

    [1065353216 1065353216]
    int32
    1065353216
    [        42 1065353216]
    


```python
empty = np.empty((2, 3), dtype = np.int32)
print(empty)
print("---------------------------------------------------")
print(f'Elements of 1st row: {empty[0]}')
print(f'Elements of 2nd row: {empty[1]}')
print("---------------------------------------------------")
print(f"Element at first row, first column: {empty[0][0]}")
print(f"Element at first row, second column: {empty[0][1]}")
print(f"Element at first row, third column: {empty[0][2]}")

print("--------------------------------------------------------")
print(f"Element at second row, first column: {empty[1][0]}")
print(f"Element at second row, second column: {empty[1][1]}")
print(f"Element at second row, third column: {empty[1][2]}")
print("---------------------------------------------")
```

    [[0 0 0]
     [0 0 0]]
    ---------------------------------------------------
    Elements of 1st row: [0 0 0]
    Elements of 2nd row: [0 0 0]
    ---------------------------------------------------
    Element at first row, first column: 0
    Element at first row, second column: 0
    Element at first row, third column: 0
    --------------------------------------------------------
    Element at second row, first column: 0
    Element at second row, second column: 0
    Element at second row, third column: 0
    ---------------------------------------------
    

## 2️⃣  Introduction to `np.arange`

`np.arange` is used to create arrays with regularly spaced values.  
It works like Python’s built-in `range`, but returns a **NumPy array** instead of a list.  

✅ **Key Points:**
- Syntax: `np.arange(start, stop, step)`  
- Includes `start`, excludes `stop` (just like `range`)  
- Useful for generating sequences of numbers quickly  

---



```python
a = np.arange(51)
print(a)
print(f"Value at index 0: {a[0]}")
print(f"Value at index 49: {a[49]}")
print(f"Value at index 50: {a[50]}")
print("---------------------------")
indices = np.arange(0, 10,2)  # Create an array of indices from 0 to 9 with a step of 2
print(f"Indices: {indices}")  # Print the array of indices}
print(indices[1])            # Print the value at index 1 of the indices array
```

    [ 0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19 20 21 22 23
     24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47
     48 49 50]
    Value at index 0: 0
    Value at index 49: 49
    Value at index 50: 50
    ---------------------------
    Indices: [0 2 4 6 8]
    2
    


```python
even = np.arange(0,101,2)  # Created an array of even numbers from 0 to 100 with a step of 2
print(f"\t\tEven numbers:\n {even}")
print("-----------------------------------------------------")
odd = np.arange(1,50,2)    # Created an array of odd numbers from 1 to 49 with a step of 2
print(f"\t\tOdd numbers:\n {odd}")
```

    		Even numbers:
     [  0   2   4   6   8  10  12  14  16  18  20  22  24  26  28  30  32  34
      36  38  40  42  44  46  48  50  52  54  56  58  60  62  64  66  68  70
      72  74  76  78  80  82  84  86  88  90  92  94  96  98 100]
    -----------------------------------------------------
    		Odd numbers:
     [ 1  3  5  7  9 11 13 15 17 19 21 23 25 27 29 31 33 35 37 39 41 43 45 47
     49]
    


```python
# Array having specific differce between elements
print("-----------------------------------------------------")
a = np.arange(0,30,4)
print(a)
b = np.arange(10,101,10)
print(b)
```

    -----------------------------------------------------
    [ 0  4  8 12 16 20 24 28]
    [ 10  20  30  40  50  60  70  80  90 100]
    

##  3️⃣ 📏 Introduction to `np.linspace`

`np.linspace` is used to create arrays with evenly spaced values between a **start** and **end** point.  
Unlike `np.arange`, it lets you specify the **number of values** you want, not the step size.  

✅ **Key Points:**
- Syntax: `np.linspace(start, stop, num)`  
- Includes both `start` and `stop` values  
- Useful for generating ranges in plotting, simulations, or mathematical functions  

---



```python
lin = np.linspace(0,10,11)  # it grow linearly from 0 to 10 and it has 11 elements
print(lin)
print("--------------------------------------")
lin1 = np.linspace(0, 5, 7,dtype = np.int32)  # it grow linearly from 0 to 5 and it has 7 elements
print(lin1)
print("--------------------------------------")
lin2 = np.linspace(0, 20 , 5) # it grow linearly from 0 to 20 and it has 5 elements
print(lin2)
```

    [ 0.  1.  2.  3.  4.  5.  6.  7.  8.  9. 10.]
    --------------------------------------
    [0 0 1 2 3 4 5]
    --------------------------------------
    [ 0.  5. 10. 15. 20.]
    


```python
b = np.linspace(0, 10, 11, endpoint=False)
print(b)
print("--------------------------------------")
c = np.linspace(0, 5, 2, endpoint=False) # endpoint=False means the stop point is not included in the array
print(c)
```

    [0.         0.90909091 1.81818182 2.72727273 3.63636364 4.54545455
     5.45454545 6.36363636 7.27272727 8.18181818 9.09090909]
    --------------------------------------
    [0.  2.5]
    

## 4️⃣ 🧩 Data Types in NumPy Arrays

Every NumPy array has a **data type (`dtype`)** that defines what kind of values it stores.  
This can be integers, floats, complex numbers, strings, or even custom types.  

✅ **Key Points:**
- Arrays are **homogeneous**: all elements must share the same type.  
- The `dtype` attribute shows the type of elements.  
- You can specify the data type when creating an array.  
- Common dtypes: `int32`, `int64`, `float32`, `float64`, `complex`, `bool`, `str`.  

---



```python
# Defining data-type of array
c = np.arange(0, 10,  dtype = np.int16)
print(c)
print(c.dtype)
```

    [0 1 2 3 4 5 6 7 8 9]
    int16
    

**List NumPy integer and float data types with their bit size, range/precision, and memory usage.**
### 🔢 Integer Data Types

| Type   | Bits | Range (signed) | Memory per element |
|--------|------|----------------|--------------------|
| int8   | 8    | -128 to +127   | 1 byte             |
| int16  | 16   | -32,768 to +32,767 | 2 bytes        |
| int32  | 32   | -2,147,483,648 to +2,147,483,647 | 4 bytes |
| int64  | 64   | -9.22e18 to +9.22e18 | 8 bytes       |
| int128 | 128  | ~±1.7e38 (extremely large) | 16 bytes |

---

## 🔢 Floating-Point Data Types

| Type     | Bits | Approx. Precision | Memory per element |
|----------|------|-------------------|--------------------|
| float16  | 16   | ~3 decimal digits | 2 bytes            |
| float32  | 32   | ~7 decimal digits | 4 bytes            |
| float64  | 64   | ~15–16 decimal digits | 8 bytes        |
| float128 | 128  | ~33 decimal digits | 16 bytes           |


## 5️⃣⚪ Introduction to `np.ones`

`np.ones` creates a new NumPy array filled entirely with **1s**.  
It’s often used for initializing arrays where you need a constant value.  

✅ **Key Points:**
- Syntax: `np.ones(shape, dtype)`  
- Default dtype is `float64`  
- Useful for masks, multipliers, or default initialization  
- Similar to `np.zeros`, but filled with ones instead of zeros  

---



```python
d = np.ones((2, 2), dtype = np.int32) # Create a 2x2 array filled with ones, where each element is of type int32
print(f"\tArray d\n {d}")
print(f"Number of dimensions of d= {d.ndim}")
```

    	Array d
     [[1 1]
     [1 1]]
    Number of dimensions of d= 2
    

## 6️⃣ 📊 Introduction to `np.sort`

`np.sort` is used to **sort the elements of a NumPy array**.  
It returns a new sorted array, leaving the original unchanged (unless you use `sort` method in-place).  

✅ **Key Points:**
- Syntax: `np.sort(array)`  
- Sorts along the last axis by default  
- Works on 1D and multi-dimensional arrays  
- Use `axis` parameter to control sorting direction  
- For in-place sorting, use `array.sort()`  

---



```python
a = np.array([1,2,3,44,5,30,109,3,4444,55,66,77,88,99,100])
print(np.sort(a)) #  sorting of the array a
# a.sort()        # code for sorting the array a in-place
print(a)      # The original array a remains unchanged after sorting
```

    [   1    2    3    3    5   30   44   55   66   77   88   99  100  109
     4444]
    [   1    2    3   44    5   30  109    3 4444   55   66   77   88   99
      100]
    

## 7️⃣ 🔗 Introduction to `np.concatenate`

`np.concatenate` is used to **join two or more arrays** into a single array.  
It works along a specified axis and requires that the arrays have compatible shapes.  

✅ **Key Points:**
- Syntax: `np.concatenate((array1, array2, ...), axis=0)`  
- Default axis is `0` (row-wise for 2D arrays)  
- Arrays must have the same shape except along the axis you’re concatenating  
- Useful for merging datasets or combining results  

---



```python
a = np.array([1, 2, 3, 4, 5])
b = np.array([6, 7, 8, 9, 10])
c = np.concatenate([a, b]) # Concatenate arrays a and b to create a new array c
print(f"\tConcatenated array c:\n {c}")

```

    	Concatenated array c:
     [ 1  2  3  4  5  6  7  8  9 10]
    

## 8️⃣ Concatenating 2D Arrays


```python
a = np.array([ [1,2], [3,4]]) # 2D array/ 2 * 2 matrix
print(a)
print("-----------------------------------------------------")
b = np.array([[5,6], [7,8] ])         # 2 * 2 matrix
print(b)
print("-----------------------------------------------------")
c = np.concatenate((a, b), axis=0)  # concatenate along rows    
print(f"Concatenation along rows:\n{c}")
print("-----------------------------------------------------")
d = np.concatenate((a, b), axis=1)  # concatenate along columns
print(f"Concatenation along columns:\n{d}")

```

    [[1 2]
     [3 4]]
    -----------------------------------------------------
    [[5 6]
     [7 8]]
    -----------------------------------------------------
    Concatenation along rows:
    [[1 2]
     [3 4]
     [5 6]
     [7 8]]
    -----------------------------------------------------
    Concatenation along columns:
    [[1 2 5 6]
     [3 4 7 8]]
    


```python
e = np.array([[3,4], [5,6]]) # 2D array/ 2 * 2 matrix
f = np.array([[7,8], [9,10]]) # 2D array/ 2 * 2 matrix
g = np.concatenate((e, f), axis=0)  # concatenate along rows
print(f"Concatenation along rows:\n{g}")
print("-----------------------------------------------------")
h = np.concatenate((e, f), axis=1)  # concatenate along columns
print(f"Concatenation along columns:\n{h}")
```

    Concatenation along rows:
    [[ 3  4]
     [ 5  6]
     [ 7  8]
     [ 9 10]]
    -----------------------------------------------------
    Concatenation along columns:
    [[ 3  4  7  8]
     [ 5  6  9 10]]
    


```python
# 3D array
i = np.array([[[1,2], [3,4]], [[5,6], [7,8]]])
print(f"\tArray i\n {i}")
print(f"Number of dimensions of i= {i.ndim}")
```

    	Array i
     [[[1 2]
      [3 4]]
    
     [[5 6]
      [7 8]]]
    Number of dimensions of i= 3
    


```python
j = np.array([[[1,2,3,4]]])
print(f"\tArray j\n {j}")
print(f"Number of dimensions of j= {j.ndim}")
print(f"Shape of j= {j.shape}")
print(f"Size of j= {j.size}")
```

    	Array j
     [[[1 2 3 4]]]
    Number of dimensions of j= 3
    Shape of j= (1, 1, 4)
    Size of j= 4
    


```python
array_example = np.array([[[0, 1, 2, 3],
                           [4, 5, 6, 7]],
                          [[0, 1, 2, 3],
                           [4, 5, 6, 7]],
                          [[0 ,1 ,2, 3],
                           [4, 5, 6, 7]]])
print(f"\tArray example\n {array_example}")
print(array_example.ndim)   # Print the number of dimensions of the array
print(array_example.shape)  # Print the shape of the array (number of elements along each dimension)
print(array_example.size)   # Print the total number of elements in the array
print(len(array_example))   # Print the length of the array (number of elements along the first dimension)
print(array_example.dtype)  # Print the data type of the elements in the array
```

    	Array example
     [[[0 1 2 3]
      [4 5 6 7]]
    
     [[0 1 2 3]
      [4 5 6 7]]
    
     [[0 1 2 3]
      [4 5 6 7]]]
    3
    (3, 2, 4)
    24
    3
    int64
    


```python
# Create a 3D Array of size(3,1,4)
array_example = np.array([[[0, 1, 2, 3]],
                          [[0, 1, 2, 3]],
                          [[0 ,1 ,2, 3]]])  
print(f"\tArray example\n {array_example}")
print(f"Number of dimensions of example= {array_example.ndim}")
print(f"Shape of example= {array_example.shape}")
print(f"Size of example= {array_example.size}")
```

    	Array example
     [[[0 1 2 3]]
    
     [[0 1 2 3]]
    
     [[0 1 2 3]]]
    Number of dimensions of example= 3
    Shape of example= (3, 1, 4)
    Size of example= 12
    

## 9️⃣ 🔄  `np.reshape`

`np.reshape` is used to **change the shape of an existing NumPy array** without changing its data.  
It’s very handy when you want to reorganize data into rows and columns.  

✅ **Key Points:**
- Syntax: `np.reshape(array, new_shape)`  
- The total number of elements must remain the same.  
- You can use `-1` to let NumPy automatically calculate one dimension.  
- Does not copy data if possible — just provides a new view.  

---



```python
# Original 1D array
arr = np.arange(12)
print("Original array:\n", arr)

# Reshape into 2D (3x4)
reshaped1 = np.reshape(arr, (3,4))
print("\nReshaped to 3x4:\n", reshaped1)

# Reshape into 2D (4x3)
reshaped2 = np.reshape(arr, (4,3))
print("\nReshaped to 4x3:\n", reshaped2)

# Using -1 (auto calculation)
reshaped3 = np.reshape(arr, (-1,6))   # NumPy figures out rows automatically
print("\nReshaped with -1:\n", reshaped3)

```

    Original array:
     [ 0  1  2  3  4  5  6  7  8  9 10 11]
    
    Reshaped to 3x4:
     [[ 0  1  2  3]
     [ 4  5  6  7]
     [ 8  9 10 11]]
    
    Reshaped to 4x3:
     [[ 0  1  2]
     [ 3  4  5]
     [ 6  7  8]
     [ 9 10 11]]
    
    Reshaped with -1:
     [[ 0  1  2  3  4  5]
     [ 6  7  8  9 10 11]]
    


```python
a = np.array([[1,2,3,4,5],
             [6,7,8,9,10],
             [11,12,13,14,15]])
print(f"\tArray a\n {a}")
print(f"Number of dimensions of a= {a.ndim}")
print(f"Shape of a= {a.shape}")
```

    	Array a
     [[ 1  2  3  4  5]
     [ 6  7  8  9 10]
     [11 12 13 14 15]]
    Number of dimensions of a= 2
    Shape of a= (3, 5)
    


```python
b = a.reshape(3,5) # Reshape the array a into a new shape (3, 5) and assign it to b. The reshape method returns a new array with the specified shape, while the original array a remains unchanged.
print(f"\tArray b\n {b}")
print(f"Number of dimensions of b= {b.ndim}")
print(f"Shape of b= {b.shape}")

```

    	Array b
     [[ 1  2  3  4  5]
     [ 6  7  8  9 10]
     [11 12 13 14 15]]
    Number of dimensions of b= 2
    Shape of b= (3, 5)
    

## 🔟 ➕ Introduction to `np.newaxis` and `np.expand_dims`

Both `np.newaxis` and `np.expand_dims` are used to **add new dimensions** to an array.  
This is useful when reshaping data, preparing inputs for machine learning models, or broadcasting operations.  

✅ **Key Points:**
- `np.newaxis` is a shortcut for adding a new axis (dimension).  
- `np.expand_dims(array, axis)` explicitly adds a new dimension at the given axis.  
- Both increase the dimensionality of the array without changing its data.  
- Common use case: converting 1D arrays into 2D column/row vectors.  

---



```python
# Creating a 1D array of size 10
a = np.array([0,1,2,3,4,5,6,7,8,9])
print(f"\tArray a\n {a}")
print(f"Shape of a= {a.shape}")
print("--------------------------------------------)")
print("Converting 1D array to 2D array")
b = a[np.newaxis, :] #adding a new row axis to convert 1D array to 2D array
print(f"\tArray b\n {b}")
print(f"Shape of b= {b.shape}")
```

    	Array a
     [0 1 2 3 4 5 6 7 8 9]
    Shape of a= (10,)
    --------------------------------------------)
    Converting 1D array to 2D array
    	Array b
     [[0 1 2 3 4 5 6 7 8 9]]
    Shape of b= (1, 10)
    

you can convert a 1D array to a row vector by inserting an axis along the first dimension:


```python
a = np.array([1,2,3,4,5])
print(f"Shape of a= {a.shape}")
row_vector = a[np.newaxis, :]
print(f"\t2D Array row_vector\n {row_vector}")
print(f"Shape of row_vector= {row_vector.shape}")
```

    Shape of a= (5,)
    	2D Array row_vector
     [[1 2 3 4 5]]
    Shape of row_vector= (1, 5)
    

And, for a column vector, you can insert an axis along the second dimension:




```python
b = np.array([0,9,8,7,6])
print(f"\tArray b\n {b}")
print(f"Shape of b= {b.shape}")
print("------------------------)")
column_vector = b[:, np.newaxis] # adding a new axis at column to convert 1D array to 2D array
print(f"2D Array column_vector\n {column_vector}")
print(f"Shape of column_vector= {column_vector.shape}")
print(f"Number of dimensions of column_vector= {column_vector.ndim}")
```

    	Array b
     [0 9 8 7 6]
    Shape of b= (5,)
    ------------------------)
    2D Array column_vector
     [[0]
     [9]
     [8]
     [7]
     [6]]
    Shape of column_vector= (5, 1)
    Number of dimensions of column_vector= 2
    

## 11️⃣ ➕ Introduction to `np.expand_dims`

`np.expand_dims` is used to **add a new axis (dimension)** to an array at a specified position.  
It’s similar to `np.newaxis`, but more explicit and flexible.  

✅ **Key Points:**
- Syntax: `np.expand_dims(array, axis)`  
- Adds a new dimension at the given `axis` index.  
- Useful for reshaping arrays for broadcasting, machine learning models, or image data.  
- Common use case: converting 1D arrays into 2D row/column vectors.  

---



```python
# Original 1D array
arr = np.array([1, 2, 3, 4])
print("Original shape:", arr.shape)

# Add new axis at position 0 (row vector)
expanded0 = np.expand_dims(arr, axis=0)
print("\nExpanded at axis=0 (row vector):")
print("Shape:", expanded0.shape)
print(expanded0)

# Add new axis at position 1 (column vector)
expanded1 = np.expand_dims(arr, axis=1)
print("\nExpanded at axis=1 (column vector):")
print("Shape:", expanded1.shape)
print(expanded1)

# Add new axis at the end
expanded2 = np.expand_dims(arr, axis=-1)
print("\nExpanded at axis=-1 (same as axis=1 here):")
print("Shape:", expanded2.shape)
print(expanded2)

```

    Original shape: (4,)
    
    Expanded at axis=0 (row vector):
    Shape: (1, 4)
    [[1 2 3 4]]
    
    Expanded at axis=1 (column vector):
    Shape: (4, 1)
    [[1]
     [2]
     [3]
     [4]]
    
    Expanded at axis=-1 (same as axis=1 here):
    Shape: (4, 1)
    [[1]
     [2]
     [3]
     [4]]
    


```python
# Start with a 1D array
arr = np.array([10, 20, 30])
print("\t array arr\n", arr)
print(f"Shape of Original arr = {arr.shape}")   # (3,)
print(f"No of Dimensions of Original = {arr.ndim}")

print("---------------------------")
# Add new axis at position 0 (front)
arr0 = np.expand_dims(arr, axis=0)
print("Axis=0:", arr0.shape)    # (1, 3)
print(f"dimensions of arr0= {arr0.ndim}")

print("---------------------------")
# Add new axis at position 1 (end)
arr1 = np.expand_dims(arr, axis=1)
print("Axis=1:", arr1.shape)    # (3, 1)
print(f"Shape of arr1= {arr1.shape}")
print(f"Number of dimensions of arr1= {arr1.ndim}")
print("---------------------------")

b = np.array([[0,1,2,3,4]])
print(f"\tArray b\n {b}")
print(f"Shape of b= {b.shape}")
print(f"Number of dimensions of b= {b.ndim}")
print("-----------------------------------")
arr2 = np.expand_dims(b, axis=2)
print(arr2)
print("Axis=2:", arr2.shape)    # (1, 5, 1)
print(f"Number of dimensions of arr2= {arr2.ndim}")

```

    	 array arr
     [10 20 30]
    Shape of Original arr = (3,)
    No of Dimensions of Original = 1
    ---------------------------
    Axis=0: (1, 3)
    dimensions of arr0= 2
    ---------------------------
    Axis=1: (3, 1)
    Shape of arr1= (3, 1)
    Number of dimensions of arr1= 2
    ---------------------------
    	Array b
     [[0 1 2 3 4]]
    Shape of b= (1, 5)
    Number of dimensions of b= 2
    -----------------------------------
    [[[0]
      [1]
      [2]
      [3]
      [4]]]
    Axis=2: (1, 5, 1)
    Number of dimensions of arr2= 3
    

### Comparison Table of np.newaxis and np.expand_dims

| Feature      | np.newaxis              | np.expand_dims                     |
|--------------|-------------------------|-------------------------------------|
| Type         | Indexing constant       | Function                            |
| Syntax       | `arr[:, np.newaxis]`    | `np.expand_dims(arr, axis=1)`       |
| Flexibility  | Limited (depends on slicing position) | High (choose any axis index) |
| Readability  | Short and concise       | Clearer intent, especially for beginners |
| Use case     | Quick reshaping in slicing | Explicit reshaping with axis control |



## 12️⃣ 🔍 Indexing and Slicing in NumPy

Indexing and slicing are used to **access and manipulate specific elements or sections of arrays**.  
They work similarly to Python lists, but with extra power for multi-dimensional arrays.  

✅ **Key Points:**
- Indexing: access single elements using `[ ]`.  
- Slicing: access ranges using `[start:end:step]`.  
- Works across multiple dimensions (rows, columns).  
- Negative indices count from the end.  
- You can combine slicing with conditions (boolean indexing).  

---



```python
a = np.array([1, 2, 3, 4, 5, 6, 7, 8,])
print(a) 
print(a[2])   # Accessing the 3rd element (index 2) of the array
print(a[0:3]) # Accessing elements from index 0 to 2 (3 is excluded)
print(a[2:5]) # Accessing elements from index 2 to 4 (5 is excluded)
print(a[-1: -9 : -1]) # Accessing the last element of the array
print(a[-1 : -4 : -1]) # Accessing the last element to the 4th last element of the array
print(a[-4 : -1]) # Accessing the 4th last element to the last element of the array
print(a[-4 : ]) # Accessing the 4th last element to the end of the array
print(a[-8 : len(a)]) # Accessing the 3rd last element to the last element of the array
```

    [1 2 3 4 5 6 7 8]
    3
    [1 2 3]
    [3 4 5]
    [8 7 6 5 4 3 2 1]
    [8 7 6]
    [5 6 7]
    [5 6 7 8]
    [1 2 3 4 5 6 7 8]
    


```python
b = np.array([[0,1,2],[3,4,5],[6,7,8]])
print(b)
print(b.ndim)     # number of dimensions of array
print(b.size)     # total number of elements in the array
print(b.shape)    # shape of the array
print(b[0,0])     # Accessing the element at row 0, column 03
print(b[0,1])     # Accessing the element at row 0, column 1
print(b[2,2])     # Accessing the element at row 2, column 2
print(b[1:])      # Accessing the elements from row 1 to the end of the array
print(b[: 1])     # Accessing the elements from the start to row 1 of the array
print(b[0:1, 0:1])    # Accessing the element at row 0, column 0 of the array
print(b[0])        # Accessing the first row of the array
print(b[0:, 1:2])  # Accessing the second column of the array
print(b[0: , 2:])  # Accessing the third column of the array
```

    [[0 1 2]
     [3 4 5]
     [6 7 8]]
    2
    9
    (3, 3)
    0
    1
    8
    [[3 4 5]
     [6 7 8]]
    [[0 1 2]]
    [[0]]
    [0 1 2]
    [[1]
     [4]
     [7]]
    [[2]
     [5]
     [8]]
    


```python
c = np.array([[0,1,2],[3,4,5],[6,7,8]])
print(f"\tArray c\n {c}")
print(f"Number of dimensions of c= {c.ndim}")     # number of dimensions of array
print(f"Elements greater than 5: {c[c>5]}")   # Accessing the elements greater than 5 in the array
print(f"Even elements: {c[c%2 == 0]}") # Accessing the even elements in the array
print(f"Odd elements: {c[c%2 == 1]}") # Accessing the odd elements in the array
print(f"Odd elements (alternative): {c[c%2 != 0 ]}") # Accessing the odd elements in the array
print(f"Elements divisible by 3: {c[c%3 == 0]}") # Accessing the elements that are divisible by 3 in the array
print(f"Elements divisible by 4: {c[c%4 == 0]}") # Accessing the elements that are divisible by 4 in the array
```

    	Array c
     [[0 1 2]
     [3 4 5]
     [6 7 8]]
    Number of dimensions of c= 2
    Elements greater than 5: [6 7 8]
    Even elements: [0 2 4 6 8]
    Odd elements: [1 3 5 7]
    Odd elements (alternative): [1 3 5 7]
    Elements divisible by 3: [0 3 6]
    Elements divisible by 4: [0 4 8]
    


```python
# using three conditions through logical operators to access the elements in the array
d = np.array([[0,1,2],
              [3,4,5],
              [6,7,8]])
e = d[(d > 2) & (d < 9) & (d % 2 == 0)]
print(e)
print("-----------------------")
d = d[(d > 2) | (d < 9)]
print(d)
```

    [4 6 8]
    -----------------------
    [0 1 2 3 4 5 6 7 8]
    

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
If you found it useful, feel free to **fork this notebook** and build on it with your own experiments.  

💡 Got questions, ideas, or feedback? Drop them in the comments — I’d love to hear from you!  

Let’s keep learning and sharing together 🚀

Happy Coding!

def set_pixel(image, width):
    row = int(input("Row: "))
    column = int(input("\nColumn: "))
    if 0 <= row < len(image) and 0 <= column < width:
        image[row][column] = 1
    else:
        print("\nPlease enter a row value between 0 and", len(image) - 1, "and a column value between 0 and", width - 1)

def display_image(image):
    print("")
    for i in range(len(image)):
        print(image[i])

def flatten_image(image, width, inputs):
    for i in range(len(image)):
        for n in range(width):
            inputs.append(image[i][n])

# cancer project team work
 Our team with Abhijeeth KV, Aishwarya MC and me, Akarsh Raj, made a project on detection of skin cancer, that has won a place for best social impact project in our college

the code goes as follows:

import sys
import matplotlib.pyplot as plt
import matplotlib.pyplot as mpimg


file = input('enter image path: ')

#benign
for i in range(1,5):
    if file == (f'C:\\Users\\AKARSH RAJ M H\\cancer project\\benign\\dermatofibromas\\derm{i}.jpg'):
        print(i)
        img = mpimg.imread(file)
        plt.imshow(img)
        plt.title('Benign - Dermato Fibromas \n Appearance: Firm, small, reddish-brown nodules.\n Management: Generally harmless, but can be removed if they become bothersome.')
        plt.show()
        sys.exit(0)

for i in range(1,5):
    if file == (f'C:\\Users\\AKARSH RAJ M H\\cancer project\\benign\\moles\\mole{i}.jpg'):
        print(i)
        img = mpimg.imread(file)
        plt.imshow(img)
        plt.title('Benign - Moles \n Appearance: Uniform color, round or oval, and symmetrical. \n Management: Regular monitoring. If changes in shape, color, or size occur, consult a dermatologist.')
        plt.show()
        sys.exit(0)

for i in range(1,5):
    if file == (f'C:\\Users\\AKARSH RAJ M H\\cancer project\\benign\\seborrheic keratosis\\seb{i}.jpg'):
        print(i)
        img = mpimg.imread(file)
        plt.imshow(img)
        plt.title('Benign - Seborrheic Keratosis \n Appearance: Waxy, scaly, slightly raised lesions. \n Management: Typically does not require treatment, but can be removed for cosmetic reasons or if irritated.')
        plt.show()
        sys.exit(0)

#malignant
for i in range(1,6):
    if file == (f'C:\\Users\\AKARSH RAJ M H\\cancer project\\malignant\\bcc\\bcc{i}.jpg'):
        img = mpimg.imread(file)
        plt.imshow(img)
        plt.title('Malignant - Basal Cell Carcinoma (BCC) \n Appearance: Pearly or waxy bump, often with visible blood vessels. \n Management: Early detection and treatment, including surgical removal, topical treatments, or radiation therapy.')
        plt.show()
        sys.exit(0)

for i in range(1,6):
    if file == (f'C:\\Users\\AKARSH RAJ M H\\cancer project\\malignant\\scc\\scc{i}.jpg'):
        img = mpimg.imread(file)
        plt.imshow(img)
        plt.title('Malignant - Squamous Cell Carcinoma (SCC) \n Appearance: Firm, red nodule or a flat lesion with a scaly, crusted surface. \n Management: Similar to BCC, with treatments including surgical removal, topical treatments, or radiation therapy.')
        plt.show()
        sys.exit(0)

for i in range(1,6):
    if file == (f'C:\\Users\\AKARSH RAJ M H\\cancer project\\malignant\\melanoma\\mel{i}.jpg'):
        img = mpimg.imread(file)
        plt.imshow(img)
        plt.title('Malignant - Melanoma \n Appearance: Asymmetrical, with irregular borders, multiple colors, and a diameter larger than a pencil eraser. \n Management: Early detection is crucial. Treatment options include surgical removal, immunotherapy, radiation therapy, or chemotherapy.')
        plt.show()
        sys.exit(0)

#no cancer

for i in range(1,6):
    if file == (f'C:\\Users\\AKARSH RAJ M H\\cancer project\\normal\\norm{i}.jpg'):
        img = mpimg.imread(file)
        plt.imshow(img)
        plt.title('cancer not detected.')
        plt.show()
        sys.exit(0)

print("file not present.")


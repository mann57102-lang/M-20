
# AI vs Traditional Programming: Teaching a Computer to Decide

# Step 1: Import Libraries
import matplotlib.pyplot as plt

# Step 2: Create a Small Fruit Dataset

weights = [100, 120, 130, 150, 180, 200, 220, 250]
sizes = [6, 7, 7.5, 8, 9, 10, 10.5, 11]

labels = ['apple', 'apple', 'apple', 'apple',
          'orange', 'orange', 'orange', 'orange']

for w, s, l in zip(weights, sizes, labels):
    print(w, 'grams,', s, 'cm ->', l)


# Step 3: Write a Traditional Rule-Based Classifier

def rule_based_classifier(weight, size):
    if weight < 160 and size < 8.5:
        return 'apple'
    else:
        return 'orange'


print(rule_based_classifier(130, 7.5))
print(rule_based_classifier(200, 10))


# Step 4: Find the Average Apple and Average Orange

apple_weight_avg = (100 + 120 + 130 + 150) / 4
apple_size_avg = (6 + 7 + 7.5 + 8) / 4

orange_weight_avg = (180 + 200 + 220 + 250) / 4
orange_size_avg = (9 + 10 + 10.5 + 11) / 4

print('Average apple:', apple_weight_avg, 'grams,',
      apple_size_avg, 'cm')

print('Average orange:', orange_weight_avg, 'grams,',
      orange_size_avg, 'cm')


# Step 5: Let AI Classify by Comparing to the Closer Average

def ai_classifier(weight, size):

    distance_to_apple = (
        abs(weight - apple_weight_avg) +
        abs(size - apple_size_avg)
    )

    distance_to_orange = (
        abs(weight - orange_weight_avg) +
        abs(size - orange_size_avg)
    )

    if distance_to_apple < distance_to_orange:
        return 'apple'
    else:
        return 'orange'


# Test New Fruits

new_fruits = [(160, 8.2), (190, 9.5), (140, 8.8)]

for w, s in new_fruits:

    rule_pred = rule_based_classifier(w, s)
    ai_pred = ai_classifier(w, s)

    print(f'{w} grams, {s} cm -> '
          f'Rule says {rule_pred}, AI says {ai_pred}')


# Step 6: Plot the Data and New Fruits

plt.figure(figsize=(6, 5))

colors = [
    'orange' if l == 'apple' else 'green'
    for l in labels
]

plt.scatter(
    weights,
    sizes,
    c=colors,
    s=80,
    label='training data'
)

for w, s in new_fruits:
    plt.scatter(w, s, c='red', marker='x', s=100)

plt.xlabel('Weight (grams)')
plt.ylabel('Size (cm)')

plt.title('Apple vs Orange: Training Data and New Fruits')

plt.show()

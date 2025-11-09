import matplotlib.pyplot as plt
import random

# القيم الأصلية
sizes_base = [100, 95, 90, 80, 80, 70, 70, 60]
prices_base = [300, 285, 270, 240, 235, 200, 205, 180]

# عدد البيانات الجديدة
n = 1000

sizes_large = []
prices_large = []

for _ in range(n):

    size = random.choice(sizes_base) + random.randint(-5, 5)
    sizes_large.append(size)

    index = sizes_base.index(min(sizes_base, key=lambda x: abs(x - size)))
    base_price = prices_base[index]
    price = base_price + random.randint(-10, 10)  # ضوضاء عشوائية
    prices_large.append(price)

print("Sample sizes:", sizes_large[:10])
print("Sample prices:", prices_large[:10])


class Houses:
    def __init__(self, sizes, prices, learning_rate=0.002, iterations=5):
        self.sizes = sizes
        self.prices = prices
        self.theta0 = 1
        self.theta1 = 3
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.cost_history = []

    # this is main equation for regrssion
    def predict(self, x):
        return self.theta0 + self.theta1 * x

    def compute_cost(self):
        m = len(self.sizes)
        predictions = [self.predict(x) for x in self.sizes]
        cost = sum((predictions[i] - self.prices[i]) ** 2 for i in range(m)) / m
        return cost, predictions

    def gradient_descent(self):
        m = len(self.sizes)
        for it in range(self.iterations):
            cost, predictions = self.compute_cost()
            self.cost_history.append(cost)

            # Compute gradients
            d_theta0 = sum(predictions[i] - self.prices[i] for i in range(m)) / m
            d_theta1 = sum((predictions[i] - self.prices[i]) * self.sizes[i] for i in range(m)) / m

            # Update parameters
            self.theta0 -= self.learning_rate * d_theta0
            self.theta1 -= self.learning_rate * d_theta1

            #print(f"Iteration {it+1}: theta0={self.theta0:.4f}, theta1={self.theta1:.4f}, cost={cost:.4f}")

    def plot_results(self):
        # Plot regression line vs actual data
        plt.figure(figsize=(8,5))
        plt.scatter(self.sizes, self.prices, color='blue', label='Actual Prices')
        predicted_prices = [self.predict(x) for x in self.sizes]
        plt.plot(self.sizes, predicted_prices, color='red', label='Regression Line')
        plt.xlabel('Size')
        plt.ylabel('Price')
        plt.title('Linear Regression')
        plt.legend()
        plt.show()

        # Plot cost function over iterations
        plt.figure(figsize=(8,5))
        plt.plot(range(1, self.iterations+1), self.cost_history, marker='o')
        plt.xlabel('Iteration')
        plt.ylabel('Cost')
        plt.title('Cost Function Over Iterations')
        plt.show()


# Example usage
sizes = [100,95,90,80,80,70,70,60]
prices = [300,285,270,240,235,200,205,180]

sizes_base = [100, 95, 90, 80, 80, 70, 70, 60]
prices_base = [300, 285, 270, 240, 235, 200, 205, 180]

n = 1000

sizes_large = []
prices_large = []

for _ in range(n):
    size = random.choice(sizes_base) + random.randint(-5, 5)
    sizes.append(size)
    
    index = sizes_base.index(min(sizes_base, key=lambda x: abs(x - size)))
    base_price = prices_base[index]
    price = base_price + random.randint(-10, 10)
    prices.append(price)
    
print("Sample sizes:", sizes_large)
print("Sample prices:", prices_large)

housesRegrisson = Houses(sizes, prices, learning_rate=0.00001, iterations=10000)
housesRegrisson.gradient_descent()
housesRegrisson.plot_results()

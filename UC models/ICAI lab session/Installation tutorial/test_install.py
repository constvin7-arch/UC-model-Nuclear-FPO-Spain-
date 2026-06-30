import numpy as np
import matplotlib.pyplot as plt
import pyomo.environ as pyo
import pandas as pd
import highspy


# Example dataset
data = {
    'Product': ['A', 'B'], 
    'Profit': [3, 5],
    'Resource1': [2, 4],
    'Resource2': [3, 2],
}
df = pd.DataFrame(data)

# Ressources disponibles
resources_available = {
    'Resource1': 100,
    'Resource2': 80,
}

# Create model
model = pyo.ConcreteModel()

products = df['Product'].tolist()

# Decision variable
model.x = pyo.Var(products, within=pyo.NonNegativeReals)

# Objective function
def objective_rule(model):
    return sum(model.x[p] * df.loc[df['Product'] == p, 'Profit'].values[0] for p in products)
model.profit = pyo.Objective(rule=objective_rule, sense=pyo.maximize)

# Constraints
def constraint_resource1_rule(model):
    return sum(model.x[p] * df.loc[df['Product'] == p, 'Resource1'].values[0] for p in products) <= resources_available['Resource1']
model.resource1 = pyo.Constraint(rule=constraint_resource1_rule)

def constraint_resource2_rule(model):
    return sum(model.x[p] * df.loc[df['Product'] == p, 'Resource2'].values[0] for p in products) <= resources_available['Resource2']
model.resource2 = pyo.Constraint(rule=constraint_resource2_rule)

# Solving
solver = pyo.SolverFactory('appsi_highs')
result = solver.solve(model)

# Results 
print("Solve status:", result.solver.status)
print("Optimal objective value:", pyo.value(model.profit))
for p in products:
    print(f"Optimal quantity for {p}: {pyo.value(model.x[p])}")


# Create figure
plt.figure(figsize=(5,5))

# Face outline (circle)
t = np.linspace(0, 2 * np.pi, 400)
x = np.cos(t)
y = np.sin(t)
plt.plot(x, y, linewidth=4)

# Eyes (two filled markers)
plt.scatter([-0.35, 0.35], [0.35, 0.35], s=300, marker='o')

# Smile (arc)
tm = np.linspace(0.8 * np.pi, 0.2 * np.pi, 300)
xm = 0.6 * np.cos(tm)
ym = 0.15 - 0.6 * np.sin(tm)
plt.plot(xm, ym, linewidth=6)

# Tidy up
plt.axis('equal')
plt.axis('off')
plt.title("Nice job !")
plt.show()
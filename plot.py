import matplotlib.pyplot as plt



x = [1, 2, 3, 4]
y = [10, 20, 25, 30]

# Using a hex code (bright cyan)
plt.plot(x, y, color='#00ffcc') 

# Other valid formats:
# plt.plot(x, y, color='cyan')      # CSS color name
# plt.plot(x, y, c='m')             # Single-letter shorthand (magenta)
# plt.plot(x, y, color=(0.2, 0.8, 1.0)) # RGB tuple (values 0 to 1)

plt.show()

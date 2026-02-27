a = [1,2,3]

result = [5,4,3]

i = 0
j = i
initial_sum = 0

for i in len(range(result)):
    if i==0:
        add = sum(result[1:])
    else:
        add = sum(result[i-1::-1]) + sum((result[i+1::]))
    initial_sum+= add 

print(initial_sum)

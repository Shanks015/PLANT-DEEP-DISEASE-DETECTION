
import os

def get_train_classes():
    start = False
    classes = []
    with open(r"d:\Client - Deep Plant Disease detection\src\datasets\plantvillage.py", "r") as f:
        for line in f:
            if "CLASS_NAMES = [" in line:
                start = True
                continue
            if start and "]" in line:
                break
            if start:
                c = line.strip().strip(",").strip('"')
                if c:
                    classes.append(c)
    return classes

def get_api_classes():
    start = False
    classes = []
    import re
    with open(r"d:\Client - Deep Plant Disease detection\leaflens-api\inference.py", "r") as f:
        for line in f:
            if "PLANT_CLASSES = [" in line:
                start = True
                content = line.split("[")[1]
            elif start:
                content = line
            else:
                continue
            
            if "]" in content:
                content = content.split("]")[0]
                start = False
            
            # Find all strings in quotes
            matches = re.findall(r'"([^"]*)"', content)
            classes.extend(matches)
            if not start:
                break
    return classes

train = get_train_classes()
api = get_api_classes()

print(f"Train: {len(train)} classes")
print(f"API:   {len(api)} classes")

for i in range(max(len(train), len(api))):
    t = train[i] if i < len(train) else "MISSING"
    a = api[i] if i < len(api) else "MISSING"
    if t != a:
        print(f"{i:2}: Train='{t}' vs API='{a}'")


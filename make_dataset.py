import os
import csv

def collect_images(root_dir, split, rows):
    """
    root_dir: 'train' or 'val' folder
    split:    'train' or 'val'
    rows:     list to store data rows
    """

    # Loop through each class folder inside train/ or val/
    for label in sorted(os.listdir(root_dir)):
        class_path = os.path.join(root_dir, label)

        # Ignore anything that is not a folder
        if not os.path.isdir(class_path):
            continue

        # Loop through all images inside class folder
        for fname in os.listdir(class_path):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                file_path = os.path.join(root_dir, label, fname)
                rows.append([file_path, label, split])

# List to store rows
rows = []

# Process train and val folders
collect_images("train", "train", rows)
collect_images("val", "val", rows)

# Save to CSV
with open("labels.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["filename", "label", "split"])
    writer.writerows(rows)

print("labels.csv created successfully!")
print("Total images processed:", len(rows))

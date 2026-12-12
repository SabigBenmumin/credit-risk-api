import csv
import os

def trainig_record(new_rec: list, filepath) -> bool:
    try:
        file_exists = os.path.exists(filepath) and os.path.getsize(filepath) > 0
        
        if file_exists:
            # เช็กตัวอักษรสุดท้ายของไฟล์ว่าใช่ \n หรือไม่
            with open(filepath, mode='rb') as f:
                f.seek(-1, os.SEEK_END)
                last_char = f.read(1)
        else:
            last_char = b'\n'

        with open(filepath, mode='a', newline="", encoding='utf-8') as f:
            if last_char not in (b'\n', b'\r'):
                f.write('\n')  # เติมขึ้นบรรทัดใหม่ก่อนเขียนข้อมูล
            writer = csv.writer(f)
            writer.writerow(new_rec)
            return True
    except Exception as e:
        print(f"Error: {e}")
        return False
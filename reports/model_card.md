# Model Card

## intro
โมเดลที่เทรนออกมานี้เป็นโมเดลสำหรับการทำนายว่าผู้กู้จะผิดนัดชำระในเดือนหน้าหรือไม่
โดยที่มีการเทรน 2 โมเดลเทียบกัน คือ
- Ligistic Regression
  - Hyper Parameter
    - max iter: 1000
    - class weight: balanced
- Hist Gradient Boosting
  - Hyper Parameter
    - max iter: 150
    - learning rate: 0.05
    - class weight: balanced

## data
ข้อมูลที่นำมาใช้ในการ `train`/`test` เป็นข้อมูลที่มาจากการวิจับเรื่องการผิดนัดชำระในการใช้ credit card ใน Taiwan
ซึ่งประกอบด้วยข้อมูลดังนี้

| Variable Name | Role    | Type    | Demographic     | Description                | missing values |
| ------------- | ------- | ------- | --------------- | -------------------------- | -------------- |
| ID            | ID      | Integer |                 |                            | no             |
| X1            | Feature | Integer |                 | LIMIT-BAL                  | no             |
| X2            | Feature | Integer | Sex             | SEX                        | no             |
| X3            | Feature | Integer | Education Level | EDUCATION                  | no             |
| X4            | Feature | Integer | Marital Status  | MARRIAGE                   | no             |
| X5            | Feature | Integer | Age             | AGE                        | no             |
| X6            | Feature | Integer |                 | PAY_0                      | no             |
| X7            | Feature | Integer |                 | PAY_2                      | no             |
| X8            | Feature | Integer |                 | PAY_3                      | no             |
| ...           | ...     | ...     | ...             | ...                        | ...            |
| X11           | Feature | Integer |                 | PAY_6                      | no             |
| X12           | Feature | Integer |                 | BILL_AMT1                  | no             |
| ...           | ...     | ...     | ...             | ...                        | ...            |
| X17           | Feature | Integer |                 | BILL_AMT6                  | no             |
| X18           | Feature | Integer |                 | PAY_AMT1                   | no             |
| ...           | ...     | ...     | ...             | ...                        | ...            |
| X23           | Feature | Integer |                 | PAY_AMT6                   | no             |
| Y             | Target  | Binary  |                 | Default payment next month | no             |

| value       | description                                       | unit/meaning                                                                                                                                                          |
| ----------- | ------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **X1**      | amount of given credit                            | (NT dollar)                                                                                                                                                           |
| **X2**      | gender                                            | (1 = male, 2 = female)                                                                                                                                                |
| **X3**      | education                                         | (1 = grauduate school, 2 = university, 3 = high school, 4 = others.)                                                                                                  |
| **X4**      | marital status                                    | (1 = married, 2 = single, 3 = others)                                                                                                                                 |
| **X5**      | age                                               | (years)                                                                                                                                                               |
| **X6-X11**  | sep2005 to apr2005 repayment status               | (-2 = no consumption, -1 = pay duly, 0 = the use of revolving credit, 1-8 represent to num of month to payment delay [note] 9 = nine month or above to payment delay) |
| **X12-X17** | sep2005 to apr2005 bill statement amount          | (NT dollar)                                                                                                                                                           |
| **X18-X23** | sep2005 to apr2005 Previous Payment Amount        | (NT dollar)                                                                                                                                                           |
| **Y**       | represent to who is default on payment next month | (1 = yes, 0 = no)                                                                                                                                                     |

>ซึ่งในการแบ่งข้อมูลผมจะแบ่ง `train` **80%** และ `test` **20%**

data source: https://archive.ics.uci.edu/dataset/350
DOI: https://doi.org/10.24432/C55S3H

## comparision
### result (ที่ treshold 0.5 <default>)
| Metrix    | Logistic Regression | Hist Gradient Boosting |
| --------- | ------------------- | ---------------------- |
| threshold | 0.5000              | 0.5000                 |
| precision | 0.4917              | 0.4645                 |
| recall    | 0.5803              | 0.6353                 |
| f1        | 0.5323              | 0.5366                 |
| accuracy  | 0.7745              | 0.7573                 |
| tn        | 3877                | 3701                   |
| fp        | 796                 | 972                    |
| fn        | 557                 | 484                    |
| tp        | 770                 | 843                    |

**จากเราสรุปได้ว่า**
จาก treshold 0.5
โมเดล HGB มี recall สูงกว่าและ FN rate ที่ต่ำกว่าทำให้เรามั่นใจได้ว่ามีโอกาสที่จะทำนายพลาดแล้วทำให้คนที่จะ default payment หลุดมายากขึ้น ในกรณีที่ FN สร้าง impact ด้านลบได้มากกว่า FP ก็ควรพิจารณาการใช้ HGB

## threshold
ผมคิดว่าเบื่องต้นการใช้ base line เป็น 0.5 ก็ดี
แต่อีกแนวคิดนึงคือการใช้ค่า prob จากการ predict มา
แล้วให้โมเดลมีสอง treshold คือ lowrisk, highrisk
ถ้าอยู่ระหว่าง treshold ทั้งสองก็เป็น medium risk
นโยบายคือถ้าอยู่ใน low risk area ก็ให้รางวัลกับลูกค้าเช่นอาจจะเพิ่มวงเงิน และถ้าอยู่ใน high risk ก็อาจจะทำการลดวงเงินหรือพักการให้กู้/รูดบัตร

## constraint
model นี้อาจไม่เหมาะกับการนำไปใช้ในการทำนายลูกค้าที่จะมากู้ยืมเงินแบบสินเชื้อเงินก้อน (Term Loan) เนื่องจาก dataset ที่นำมา train โมเดลเป็น dataset ที่มาจากการกู้ยืมแบบ Revolving credit/credit card
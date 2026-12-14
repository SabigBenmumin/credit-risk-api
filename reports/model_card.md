# Model Card

## intro
โมเดลที่เทรนออกมานี้เป็นโมเดลสำหรับการทำนายว่าผู้กู้จะผิดนัดชำระในเดือนหน้าหรือไม่\

**intput** / **output**
- input: ข้อมูล ประวัติการใช้และชำระหนี้บัตรเครดิต และ features ที่ได้จากการทำ features engineer
- output:
  - class 1: default หรือก็คือลูกค้าผิดนัดชำระหนี้
  - class 0: ลูกค้าจ่ายหนี้ตรงเวลา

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
>[!note] Notice
version อ้างอิงเป็นการ train version 1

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

>[!note] สัดส่วนข้อมูล
ซึ่งในการแบ่งข้อมูลผมจะแบ่ง `train` **80%** และ `test` **20%** \
จากข้อมูลทั้งหมด 30,000 records มี default class ประมาณ 22%

data source: https://archive.ics.uci.edu/dataset/350
DOI: https://doi.org/10.24432/C55S3H

## comparision
เป็นการ compare ด้วย cv โดยใช้ค่า roc_auc และ recall
| values                  | Logistic Regression                       | Hist Gradient Boosting                     |
| ----------------------- | ----------------------------------------- | ------------------------------------------ |
| cv_roc_auc (mean ± std) | 0.7681170318183991 ± 0.004882208785460769 | 0.7814191539889374 ± 0.0038834934181310506 |
| recall (mean ± std)     | 0.5765647658553297 ± 0.010515727306227329 | 0.6279913949637108 ± 0.004892568499478756  |

จาก cv เราจะเห็นว่า **HGB** (Hist Gradient Boosting) เหมาะกว่า **LR** (Linear Regression) บน dataset นี้
โดยที่ **LR** ทำ **ROC-AUC** ไปได้ 0.7681170318183991 และ **HGB** ทำได้ถึง 0.7814191539889374
ทำให้เราเลือกใช้ model: **Hist Gradient Boosint** บนข้อมูลนี้

## threshold and result
ตอนนี้ใช้ treshold เป็น `0.22027573111004092` ซึ่งได้จากการที่เรากำหนดนโยบายว่าต้องได้ recall >= 95%
แต่ในการใช้งานจริงเราอาจจะต้องเพิ่ม treshold อีกหนึ่งค่าเนื่องจากมองว่า treshold ที่ recall >= 95% นั้นเคร่งมากทำให้อาจจะเสียโอกาสจากลูกค้ากลุ่มที่มีความเสี่ยงน้อยรองลงมา

สาเหตุที่ให้ recall >= 95% เป็นสิ่งที่เลือก treshold เนื่องจากเราต้องการคัดคนอย่างเข้มงวด
และยิ่งลูกค้าวงเงินสูงความเสียหายจาก **FN** ก็ยิ่งแพง

จากการ test ได้ผลที่ *threshold = 0.22027573111004092* ดังนี้
| matrix            | value              |
| ----------------- | ------------------ |
| test ROC-AUC      | 0.7872490897136962 |
| precision class 1 | 0.2646198830409357 |
| recall class 1    | 0.9547852298417483 |
| accuracy          | 0.4031666666666667 |
| macro f1          | 0.4029473327354285 |

## constraint
model นี้อาจไม่เหมาะกับการนำไปใช้ในการทำนายลูกค้าที่จะมากู้ยืมเงินแบบสินเชื้อเงินก้อน (Term Loan) เนื่องจาก dataset ที่นำมา train โมเดลเป็น dataset ที่มาจากการกู้ยืมแบบ Revolving credit/credit card
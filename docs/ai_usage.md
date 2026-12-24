# AI assistance and verification

AI helped draft Python and SQL, structure the dashboard, generate tests, format the PDFs, and write documentation. The dashboard's question answering uses rules and Pandas calculations. It does not call a language model.

## Checking the fee projection

An earlier AI draft added ₹25 for every night delivery. Control customers already paid ₹25. Only the 15,754 deliveries in the waiver group could generate additional fee revenue at unchanged volume.

- Fee recovery equals 15,754 × ₹25 = ₹3,93,850.
- Four fewer shifts per night save 4 × 56 × ₹2,300 = ₹5,15,200 if all four costs can be avoided.
- The resulting eight-week contribution is −₹6,31,513.43 + ₹3,93,850 + ₹5,15,200 = ₹2,77,536.57.

The simulator in `src/simulator.py` subtracts the fee already collected on each order. The same calculation can be checked by grouping post-launch night deliveries by experiment group and inspecting fees and counts. The volume assumption is tested separately in `results/scenarios.csv`.

## Other checks

- An early calculation used the full discounted basket as revenue. The cost sheet specifies a 22% merchandise margin. A ₹500 basket with ₹50 off and a ₹20 fee gives ₹119 in revenue.
- Customers can place several orders. The experiment aggregates outcomes by assigned customer and uses customer-level ratio calculations for average order value.
- An early interpretation attributed the night on-time advantage to traffic. The data measure delivery time but do not identify the cause of the difference.
- The build compares SQL results with Pandas and reconciles store charges to ₹20,60,800. Both calculations share cleaned inputs, so agreement alone cannot rule out a cleaning error.

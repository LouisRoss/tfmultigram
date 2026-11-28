from collections import defaultdict
import os
import shutil
import sys
import pathlib
import duckdb

CSV_SOURCE_FOLDER = '/record/multigram/internal'
CSV_FOLDER = 'internal_data'
DB_FILE = 'multigram_internal.duckdb'

def GetNewRawData(internal_number) -> bool:
    shutil.rmtree(CSV_FOLDER, ignore_errors=True)
    source_path = f'{CSV_SOURCE_FOLDER}{internal_number}'
    if not os.path.exists(source_path):
        print(f'No data found for internal number {internal_number}.')
        return False

    shutil.copytree(source_path, CSV_FOLDER)
    return True

def InitializeDuckDB(con):
    internal_data_path = pathlib.Path(CSV_FOLDER)
    if not internal_data_path.exists():
        print(f'Internal data folder does not exist: {CSV_FOLDER}')
        return
    synaptic_files = [file for file in internal_data_path.glob('*_synaptic_contribution.csv') if file.is_file()]

    for distance in range(1, len(synaptic_files) + 1):
        csv_file = CSV_FOLDER + f'/{distance}_synaptic_contribution.csv'
        internal_csv_path = pathlib.Path(csv_file)
        if not internal_csv_path.exists():
            print(f'CSV file for distance {distance} does not exist: {csv_file}')
            continue
        synaptic_table_name = f'synaptic_contribution_{distance}'
        con.execute(f"""
            CREATE TABLE IF NOT EXISTS {synaptic_table_name} AS
            SELECT *
            FROM read_csv_auto('{csv_file}', HEADER=true, AUTO_DETECT=true)
        """)
        print(f'Created table {synaptic_table_name} from {csv_file}')

def QueryTokensWithNonZeroSum(con, sequence: int, distance: int):
    # Fetch column names for the specified distance table
    columns = con.execute(f"""
        SELECT column_name 
        FROM information_schema.columns 
        WHERE table_name = 'synaptic_contribution_{sequence}' 
        AND data_type IN ('BIGINT', 'INTEGER', 'DOUBLE', 'FLOAT')
    """).fetchall()
    column_names = [col[0] for col in columns[3:]]

    # Build a query to check which ones have a non-zero sum
    sum_checks = ", ".join([f"SUM({c}) AS {c}" for c in column_names])
    sums_result = con.execute(f"SELECT {sum_checks} FROM synaptic_contribution_{sequence} WHERE distance = {distance}").fetchone()

    # Keep only columns where the sum is not zero
    active_columns = [
        name for name, total in zip(column_names, sums_result) if total != 0
    ]
    predicates = " AND ".join([f"{c} != 0" for c in active_columns])

    # Query your final data with just the active columns
    print(f'Active columns with non-zero sum for distance {distance}: {active_columns}')
    final_query = f"SELECT token, {', '.join(active_columns)} FROM synaptic_contribution_{sequence} WHERE distance = {distance} AND {predicates}"
    df = con.execute(final_query).df()
    print(df)
    return df, active_columns

def ChainQueryTokensWithNonZeroSum(con):
    for sequence in range(1, 9):  # Assuming distances from 1 to 5
        arbiter = {}
        for distance in range(1, sequence + 1):
          df, active_tokens = QueryTokensWithNonZeroSum(con, sequence, distance)
          #print(df)
          activations = df.to_dict(orient='records')
          #print(activations)
          sorted_items = sorted(activations, key=lambda item: list(item.values())[1], reverse=True)
          for item in sorted_items[:5]:
              values = list(item.values())
              print(f"{values[0]}: {values[1]}")

          if distance == 1:
            for activation in activations:
                token = activation['Token']
                # Minimize end-of-sentence so that any other token is more likely to be chosen as the next token
                if token in ['period_', 'question_', 'exclamation_']:
                    arbiter[token] = 1
                else:
                    arbiter[token] = list(activation.values())[1]  # Assuming the first value after 'token' is the relevant one
            print(f'Initial activations for sequence {sequence}: {dict(arbiter)}')
          else:
            #print(f'Activation keys for sequence {sequence}, distance {distance}: {[activation["Token"] for activation in activations]}')
            common_tokens = set(arbiter.keys()).intersection({activation['Token'] for activation in activations})
            print(f'Common tokens for sequence {sequence}, distance {distance}: {common_tokens}')
            arbiter_temp = {}
            for token in common_tokens:
                #arbiter[token] = list(next((activation for activation in activations if activation['Token'] == token), {}).values())[1]
                activation_value = 0
                for activation in activations:
                    if activation['Token'] == token:
                        # Minimize end-of-sentence so that any other token is more likely to be chosen as the next token
                        if token in ['period_', 'question_', 'exclamation_']:
                            activation_value = 1
                        elif token in ['comma_']:
                            activation_value = 2
                        else:
                            activation_value = list(activation.values())[1]
                        break
                arbiter_temp[token] = arbiter[token] + activation_value
            arbiter = arbiter_temp  # Update the original arbiter with the new values
        print(f'Aggregated activations for sequence {sequence}: {arbiter}')
        if len(arbiter) > 0:
            print(f'Predicted next token for sequence {sequence}: {max(arbiter, key=arbiter.get)}')
        else:
            print(f'No common tokens found for sequence {sequence}, no next token predicted.')
        print()


def Run(internal_number):
    if internal_number >= 0:
        db_path = pathlib.Path(DB_FILE)
        if db_path.exists():
            print(f'Deleting existing database file: {DB_FILE}')
            db_path.unlink()  # This will remove the file

    con = duckdb.connect(DB_FILE)

    if internal_number >= 0:
        if not GetNewRawData(internal_number):
            return

        InitializeDuckDB(con)

    df = ChainQueryTokensWithNonZeroSum(con)
    #df = QueryTokensWithNonZeroSum(con, 1, 1, 'once')
    print(df)

    # Example query to fetch data from the synaptic_contribution table
    result = con.execute('SELECT * FROM synaptic_contribution_1').fetchall()
    print(f'Fetched {len(result)} rows from synaptic_contribution_1 table.')

    result = con.execute('SELECT token, once FROM synaptic_contribution_1 WHERE distance = 1 AND once > 0').fetchall()
    for row in result:
        print(f'Token: {row[0]}, Once: {row[1]}')

    result = con.execute('SELECT SUM(upon) FROM synaptic_contribution_1 WHERE distance = 2').fetchall()
    print(f'Sum of "upon" for distance = 2: {result[0][0]}')

    # Close the connection
    con.close()

# Execution starts here.
if __name__ == "__main__":
    internal_number = -1
    if len(sys.argv) > 1:
        internal_number = int(sys.argv[1])

    Run(internal_number)

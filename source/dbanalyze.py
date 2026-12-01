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

def QueryTokensWithNonZeroSum(con, log_file, sequence: int, distance: int):
    # Fetch column names for the specified distance table
    columns = con.execute(f"""
        SELECT column_name 
        FROM information_schema.columns 
        WHERE table_name = 'synaptic_contribution_{sequence}' 
        AND data_type IN ('BIGINT', 'INTEGER', 'DOUBLE', 'FLOAT')
    """).fetchall()
    column_names = [col[0] for col in columns[3:]]

    # Build a query to check which ones have a non-zero sum
    print(f' {distance}', end=' ')
    sum_checks = ", ".join([f"SUM({c}) AS {c}" for c in column_names])
    sums_result = con.execute(f"SELECT {sum_checks} FROM synaptic_contribution_{sequence} WHERE distance = {distance}").fetchone()

    # Keep only columns where the sum is not zero
    active_columns = [
        name for name, total in zip(column_names, sums_result) if total != 0
    ]
    predicates = " AND ".join([f"{c} != 0" for c in active_columns])
    if len(active_columns) > 0:
        predicates = " AND " + predicates

    # Query your final data with just the active columns
    log_file.write(f'Active columns with non-zero sum for distance {distance}: {active_columns}\n')
    final_query = f"SELECT token, {', '.join(active_columns)} FROM synaptic_contribution_{sequence} WHERE distance = {distance} {predicates}"
    df = con.execute(final_query).df()
    #log_file.write(df.to_string())
    return df, active_columns

def ChainQueryTokensWithNonZeroSum(con, log_file):
    sequence_count = con.execute("SELECT COUNT(*) FROM duckdb_tables()").fetchone()[0]
    print(f'Proccessing {sequence_count} sequences for token predictions.')
    for sequence in range(1, sequence_count + 1):
        log_file.write(f'--------------------------------- Processing sequence {sequence} -------------------------------\n')
        print(f'Processing sequence {sequence}, distance ', end=' ')
        arbiter = {}
        max_distance = con.execute(f"SELECT MAX(distance) FROM synaptic_contribution_{sequence}").fetchone()
        max_distance = min(max_distance[0], sequence)
        for distance in range(1, max_distance + 1):
          df, active_tokens = QueryTokensWithNonZeroSum(con, log_file, sequence, distance)
          #print(df)
          activations = df.to_dict(orient='records')
          sorted_items = sorted(activations, key=lambda item: list(item.values())[1] if len(list(item.values())) > 1 else 0, reverse=True)
          for item in sorted_items[:5]:
              values = list(item.values())
              if len(values) > 1:
                  log_file.write(f"{values[0]}: {values[1]}\n")

          if distance == 1:
            for activation in activations:
                token = activation['Token']
                # Minimize end-of-sentence so that any other token is more likely to be chosen as the next token
                if token in ['period_', 'question_', 'exclamation_']:
                    arbiter[token] = 1
                else:
                    activation_values = list(activation.values())
                    if len(activation_values) > 1:
                        arbiter[token] = activation_values[1]
            log_file.write(f'Initial activations for sequence {sequence}: {dict(arbiter)}\n')
          else:
            common_tokens = set(arbiter.keys()).intersection({activation['Token'] for activation in activations})
            log_file.write(f'Common tokens for sequence {sequence}, distance {distance}: {common_tokens}\n')
            arbiter_temp = {}
            for token in common_tokens:
                activation_value = 0
                for activation in activations:
                    if activation['Token'] == token:
                        # Minimize end-of-sentence so that any other token is more likely to be chosen as the next token
                        if token in ['period_', 'question_', 'exclamation_']:
                            activation_value = 1
                        elif token in ['comma_']:
                            activation_value = 2
                        else:
                            activation_value = list(activation.values())[1] if len(list(activation.values())) > 1 else 0
                        break
                arbiter_temp[token] = arbiter[token] + activation_value
            arbiter = arbiter_temp  # Update the original arbiter with the new values
          log_file.write('\n')
        print()
        log_file.write(f'Aggregated activations for sequence {sequence}: {arbiter}\n')
        if len(arbiter) > 0:
            log_file.write(f'Predicted next token for sequence {sequence}: {max(arbiter, key=arbiter.get)}\n')
            print(f'Predicted next token for sequence {sequence}: {max(arbiter, key=arbiter.get)}')
        else:
            log_file.write(f'No common tokens found for sequence {sequence}, no next token predicted.\n')
            print(f'No common tokens found for sequence {sequence}, no next token predicted.')
        print()
        log_file.write('\n\n')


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

    analyze_path = f'./'
    if internal_number >= 0:
        analyze_path = f'{CSV_SOURCE_FOLDER}{internal_number}'
    with open(analyze_path + '/analyze.log', 'w', encoding='utf-8') as analyze_file:
        df = ChainQueryTokensWithNonZeroSum(con, analyze_file)
        #analyze_file.write(df.to_string())

     # Close the connection
    con.close()

# Execution starts here.
if __name__ == "__main__":
    internal_number = -1
    if len(sys.argv) > 1:
        internal_number = int(sys.argv[1])

    Run(internal_number)
